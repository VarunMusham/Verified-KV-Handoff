"""The faults that the experiments inject: into the values of one head for up to 32 tokens, or into a conversion between BF16 and MX."""
import torch

SPAN = 32                                                                     # tokens hit by one fault
VALUES = ("one_bit", "zero_lane", "zero_block", "stale", "stuck_lane", "swapped")
CONVERT = ("scale_off", "scale_stale", "codes_zeroed", "blocks_swapped", "stuck_bit")


def draw(rng, D, i):
    """Everything that defines one fault, as plain numbers, so that it can be sent to the other process."""
    b = rng.randrange(D // 32)
    return dict(values=VALUES[i % len(VALUES)], convert=CONVERT[i % len(CONVERT)], block=b, other=(b + 1) % (D // 32), lane=rng.randrange(32),
                bit=rng.randrange(15), code_bit=rng.randrange(8), row=rng.randrange(SPAN), col=rng.randrange(D), off=rng.choice((-3, -2, -1, 1, 2, 3)))


def corrupt_values(x, donor, f):
    """x, donor [SPAN, D] in BF16."""
    if f["values"] == "stale": return donor.clone()
    x = x.clone(); raw = x.view(torch.int16); cut = lambda b: slice(32 * b, 32 * b + 32)
    if f["values"] == "one_bit": raw[f["row"], f["col"]] ^= 1 << f["bit"]
    elif f["values"] == "zero_lane": x[:, f["lane"]::32] = 0
    elif f["values"] == "zero_block": x[:, cut(f["block"])] = 0
    elif f["values"] == "stuck_lane": raw[:, f["lane"]::32] |= 1 << f["bit"]
    else: a, b = x[:, cut(f["block"])].clone(), x[:, cut(f["other"])].clone(); x[:, cut(f["block"])], x[:, cut(f["other"])] = b, a
    return x


def corrupt_conversion(codes, scales, f):
    """codes [SPAN, D], scales [SPAN, D / 32], changed in place."""
    b, cut = f["block"], lambda b: slice(32 * b, 32 * b + 32)
    if f["convert"] == "scale_off": scales[:, b] = (scales[:, b].int() + f["off"]).clamp(0, 254).to(torch.uint8)
    elif f["convert"] == "scale_stale": scales[:, b] = scales[:, b].roll(1)
    elif f["convert"] == "codes_zeroed": codes[:, cut(b)] = 0
    elif f["convert"] == "blocks_swapped": x = codes[:, cut(b)].clone(); codes[:, cut(b)] = codes[:, cut(f["other"])]; codes[:, cut(f["other"])] = x
    else: codes[:, f["lane"]::32] |= 1 << f["code_bit"]
