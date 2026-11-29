"""Recognizers: (1) StructLPR - structure-aware parallel decoder with per-position charset constraints,
(2) LPRNetCTC - CTC baseline for comparison."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .common import CHARS, CHAR2IDX, PROVINCES, NUM_CLASSES

MAX_LEN = 8
_LET = set("ABCDEFGHJKLMNPQRSTUVWXYZ")
_DIG = set("0123456789")
_PROV = set(PROVINCES[:-1])
_SUFFIX = set("警学港澳挂使领临")


def build_position_mask(allow_I_O=True):
    """(MAX_LEN, NUM_CLASSES) bool mask of allowed classes per slot. Class 0 = empty (only slot 7).
    Rule (holds for CCPD/CRPD/CBLPRD incl. tractor & embassy plates): Chinese characters appear only
    in slot 0 (province) and the last slots (suffix 警/学/使/领/挂/港/澳/临); middle slots are alphanumeric."""
    m = torch.zeros(MAX_LEN, NUM_CLASSES, dtype=torch.bool)
    for c, i in CHAR2IDX.items():
        alnum = c in _LET or c in _DIG or (allow_I_O and c in ("I", "O"))
        if c in _PROV or c in _DIG:
            m[0, i] = True  # digits: embassy plates (e.g. 212597使)
        if alnum:
            m[1:, i] = True
        if c in _SUFFIX:
            m[6:, i] = True
    m[7, 0] = True  # 7-char plates leave slot 7 empty
    return m


def conv_bn(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Block(nn.Module):
    def __init__(self, i, o, s):
        super().__init__()
        self.a, self.b = conv_bn(i, o, s), nn.Sequential(nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o))
        self.sc = nn.Identity() if (i == o and s == 1) else nn.Sequential(nn.Conv2d(i, o, 1, s, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        return F.relu(self.b(self.a(x)) + self.sc(x))


class Backbone(nn.Module):
    """64x192 -> C x 8 x 24 feature map (stride 8)."""
    def __init__(self, c=(32, 64, 128, 192)):
        super().__init__()
        self.net = nn.Sequential(conv_bn(3, c[0], 1), Block(c[0], c[1], 2), Block(c[1], c[1], 1),
                                 Block(c[1], c[2], 2), Block(c[2], c[2], 1),
                                 Block(c[2], c[3], 2), Block(c[3], c[3], 1))
        self.out_c = c[3]

    def forward(self, x):
        return self.net(x)


class StructLPR(nn.Module):
    """Slot-attention parallel decoder: each of the MAX_LEN character slots predicts its own spatial
    attention map over the feature grid (glimpse), slots then exchange information through a light
    self-attention layer, and position-specific heads with charset masks classify each slot."""
    def __init__(self, d=192, heads=6, layers=1, use_mask=True, use_queries=True, use_rel=True, len_weight=0.2,
                 ls="restricted", ls_eps=0.05):
        super().__init__()
        self.use_rel, self.len_weight = use_rel, len_weight  # ablation switches (slot interaction, 7/8 aux head)
        assert ls in ("restricted", "plain", "none")
        self.ls, self.ls_eps = ls, ls_eps  # label smoothing: over allowed classes / over all classes / off
        self.bb = Backbone((32, 64, 128, d))
        self.att = nn.Sequential(nn.Conv2d(d, d, 3, 1, 1, bias=False), nn.BatchNorm2d(d), nn.ReLU(inplace=True),
                                 nn.Conv2d(d, MAX_LEN, 1))
        self.use_queries = use_queries
        self.queries = nn.Parameter(torch.randn(MAX_LEN, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, d * 2, 0.1, batch_first=True, norm_first=True)
        self.rel = nn.TransformerEncoder(enc, layers) if use_rel else None  # no unused params in the ablation
        self.cls = nn.ModuleList([nn.Linear(d, NUM_CLASSES) for _ in range(MAX_LEN)])  # position-specific heads
        self.len_head = nn.Linear(d, 2)  # plate type: 7 vs 8 chars (aux)
        self.use_mask = use_mask
        self.register_buffer("mask", build_position_mask(), persistent=False)

    def forward(self, x, return_att=False):
        f = self.bb(x)  # B,d,8,24
        a = self.att(f).flatten(2).softmax(-1)  # B,8,HW
        g = torch.bmm(a, f.flatten(2).transpose(1, 2))  # B,8,d glimpses
        if self.use_queries:
            g = g + self.queries.unsqueeze(0)
        h = self.rel(g) if self.use_rel else g
        logits = torch.stack([self.cls[i](h[:, i]) for i in range(MAX_LEN)], 1)  # B,8,C
        self._raw = logits if (self.training and self.ls == "plain") else None  # plain LS trains on unmasked logits
        if self.use_mask:
            logits = logits.masked_fill(~self.mask.unsqueeze(0), -1e4)
        out = (logits, self.len_head(h.mean(1)))
        return out + (a.view(x.size(0), MAX_LEN, *f.shape[2:]),) if return_att else out

    @staticmethod
    def decode(logits):
        ids = logits.argmax(-1)
        return ["".join(CHARS[i] for i in row if i != 0) for row in ids.tolist()]

    def loss(self, out, target, ntype):
        """CE with label smoothing restricted to the classes allowed at each slot (default). Ablations:
        ls='plain' is standard label smoothing over all classes on the unmasked logits (the mask is applied only
        at inference). Smoothing over masked -1e4 logits is ill-defined (target mass on impossible classes) and
        diverged to val acc 0 in the first run (abl_plainls, loss ~254); ls='none' is plain CE."""
        logits, lt = out
        if self.ls == "plain" and getattr(self, "_raw", None) is not None:
            logits = self._raw
        eps = 0.0 if self.ls == "none" else self.ls_eps
        logp = logits.log_softmax(-1)  # B,8,C
        nll = -logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)  # B,8
        if eps:
            allowed = self.mask.unsqueeze(0).float() if (self.use_mask and self.ls == "restricted") else torch.ones_like(logp)
            smooth = -(logp * allowed).sum(-1) / allowed.sum(-1)
            ce = ((1 - eps) * nll + eps * smooth).mean()
        else:
            ce = nll.mean()
        return ce + self.len_weight * F.cross_entropy(lt, ntype) if self.len_weight else ce


class LPRNetCTC(nn.Module):
    """Light CTC baseline (conv stack -> pooled to width 24 -> linear)."""
    def __init__(self, c=(32, 64, 128, 192)):
        super().__init__()
        self.bb = Backbone(c)
        self.fc = nn.Linear(c[3] * 8, NUM_CLASSES)

    def forward(self, x):
        f = self.bb(x)  # B,C,8,24
        f = f.permute(0, 3, 1, 2).flatten(2)  # B,24,C*8
        return self.fc(f)  # B,24,K

    @staticmethod
    def decode(logits):
        out = []
        for row in logits.argmax(-1).tolist():
            s, prev = [], 0
            for i in row:
                if i != prev and i != 0:
                    s.append(CHARS[i])
                prev = i
            out.append("".join(s))
        return out

    @staticmethod
    def loss(logits, targets, lengths):
        lp = logits.log_softmax(-1).transpose(0, 1)
        il = torch.full((logits.size(0),), logits.size(1), dtype=torch.long, device=logits.device)
        return F.ctc_loss(lp, targets, il, lengths, blank=0, zero_infinity=True)


class _SmallBasicBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        q = o // 4
        self.block = nn.Sequential(nn.Conv2d(i, q, 1), nn.ReLU(), nn.Conv2d(q, q, (3, 1), padding=(1, 0)), nn.ReLU(),
                                   nn.Conv2d(q, q, (1, 3), padding=(0, 1)), nn.ReLU(), nn.Conv2d(q, o, 1))

    def forward(self, x):
        return self.block(x)


class LPRNet(nn.Module):
    """Original LPRNet (Zherzdev & Gruzdev 2018), following the widely used PyTorch port (sirius-ai/LPRNet_Pytorch):
    24x94 input, small basic blocks, channel-strided max-pooling, global-context concat, 18 CTC steps.
    The input is resized from 64x192 to 24x94 inside forward. One deviation: the global-context normaliser
    (mean of squares) is computed per image, not over the whole batch, so outputs do not depend on batch size."""
    def __init__(self, dropout=0.5):
        super().__init__()
        K = NUM_CLASSES
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1), nn.BatchNorm2d(64), nn.ReLU(),                      # 0-2
            nn.MaxPool3d((1, 3, 3), (1, 1, 1)),
            _SmallBasicBlock(64, 128), nn.BatchNorm2d(128), nn.ReLU(),                  # 4-6
            nn.MaxPool3d((1, 3, 3), (2, 1, 2)),
            _SmallBasicBlock(64, 256), nn.BatchNorm2d(256), nn.ReLU(),
            _SmallBasicBlock(256, 256), nn.BatchNorm2d(256), nn.ReLU(),                 # 10-13
            nn.MaxPool3d((1, 3, 3), (4, 1, 2)), nn.Dropout(dropout),
            nn.Conv2d(64, 256, (1, 4)), nn.BatchNorm2d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv2d(256, K, (13, 1)), nn.BatchNorm2d(K), nn.ReLU())                  # 20-22
        self.container = nn.Conv2d(448 + K, K, 1)

    def forward(self, x):
        x = F.interpolate(x, size=(24, 94), mode="bilinear", align_corners=False)
        keep = []
        for i, layer in enumerate(self.backbone):
            x = layer(x)
            if i in (2, 6, 13, 22):
                keep.append(x)
        ctx = []
        for i, f in enumerate(keep):
            if i < 2:
                f = F.avg_pool2d(f, 5, 5)
            elif i == 2:
                f = F.avg_pool2d(f, (4, 10), (4, 2))
            ctx.append(f / f.float().pow(2).mean((1, 2, 3), keepdim=True).clamp_min(1e-6).to(f.dtype))
        return self.container(torch.cat(ctx, 1)).mean(2).transpose(1, 2)  # B,18,K

    decode = staticmethod(LPRNetCTC.decode)
    loss = staticmethod(LPRNetCTC.loss)


class CRNN(nn.Module):
    """CRNN (Shi et al., TPAMI 2017): 7-layer VGG-style CNN, 2 x BiLSTM(256), CTC. Input resized to 32x128
    (height 32 as in the paper), giving 33 time steps."""
    def __init__(self, nh=256):
        super().__init__()
        cfg = [(3, 64, False), "P", (64, 128, False), "P", (128, 256, True), (256, 256, False), "Pw",
               (256, 512, True), (512, 512, True), "Pw"]
        layers = []
        for c in cfg:
            if c == "P":
                layers.append(nn.MaxPool2d(2, 2))
            elif c == "Pw":
                layers.append(nn.MaxPool2d((2, 2), (2, 1), (0, 1)))
            else:
                i, o, bn = c
                layers += [nn.Conv2d(i, o, 3, 1, 1)] + ([nn.BatchNorm2d(o)] if bn else []) + [nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(512, 512, 2, 1, 0), nn.BatchNorm2d(512), nn.ReLU(inplace=True)]
        self.cnn = nn.Sequential(*layers)
        self.rnn = nn.LSTM(512, nh, num_layers=2, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(2 * nh, NUM_CLASSES)

    def forward(self, x):
        x = F.interpolate(x, size=(32, 128), mode="bilinear", align_corners=False)
        f = self.cnn(x).squeeze(2).transpose(1, 2)  # B,33,512
        with torch.autocast(x.device.type, enabled=False):
            h, _ = self.rnn(f.float())
        return self.fc(h)

    decode = staticmethod(LPRNetCTC.decode)
    loss = staticmethod(LPRNetCTC.loss)


# recognizer kinds stored in checkpoints (ck["args"]["model"]); ablations only switch StructLPR components
CTC_KINDS = frozenset({"ctc", "lprnet", "crnn"})  # sequence (T,K) output, CTC loss / greedy CTC decoding
REC_KINDS = {
    "struct": StructLPR,
    "struct_nomask": lambda: StructLPR(use_mask=False),   # w/o position charset mask
    "struct_norel": lambda: StructLPR(use_rel=False),     # w/o slot self-attention
    "struct_nolen": lambda: StructLPR(len_weight=0.0),    # w/o 7/8-char auxiliary loss
    "struct_nols": lambda: StructLPR(ls="none"),          # w/o label smoothing
    "struct_plainls": lambda: StructLPR(ls="plain"),      # plain (unrestricted) label smoothing
    "struct_deep": lambda: StructLPR(d=256, heads=8, layers=2),  # capacity control
    "ctc": LPRNetCTC,
    "lprnet": LPRNet,      # public baseline, original architecture
    "crnn": CRNN,          # public baseline
}


def build_recognizer(kind):
    if kind not in REC_KINDS:
        raise ValueError(f"unknown recognizer kind {kind!r}; choose from {sorted(REC_KINDS)}")
    return REC_KINDS[kind]()
