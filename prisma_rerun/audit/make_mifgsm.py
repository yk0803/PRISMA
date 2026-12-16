"""Writes protect_mifgsm.py: a COPY of protect.py whose update is canonical MI-FGSM
(gradient normalised by its mean absolute value, sign of the momentum as the step). protect.py is not touched.
Only the two update lines change; everything else (targets, augmentation, smoothing, stop rule, cap) is identical."""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
R = [("            g = g / (g.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-12)\n",
      "            g = g / (g.abs().flatten(1).mean(dim=1).view(-1, 1, 1, 1) + 1e-12)  # MI-FGSM: L1 (mean-abs) normalisation\n"),
     ("adv.detach() + a.alpha * mom - x0", "adv.detach() + a.alpha * mom.sign() - x0")]
for o, n in R:
    if s.count(o) != 1: sys.exit(f'!! anchor found {s.count(o)}x: {o.strip()}')
    s = s.replace(o, n)
open(dst, 'w').write(s); print('written', dst)
