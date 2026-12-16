# Writes protect_mom.py = protect.py plus three flags; protect.py itself is not touched.
#   --mom-norm     line 182: step alpha*mom/||mom||_2 (per image, as line 180)
#   --ti-grad K    blur the gradient g (Gaussian K x K, --sigma) before the normalisation of line 180
#   --sign-step    canonical MI-FGSM: L1 (mean-abs) normalisation at line 180 and alpha*sign(mom) at line 182
import sys, py_compile
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
R = [
("    ap.add_argument('--limit', type=int, default=0, help='smoke test: only the first N images')\n",
 "    ap.add_argument('--limit', type=int, default=0, help='smoke test: only the first N images')\n"
 "    ap.add_argument('--mom-norm', action='store_true', help='step alpha*mom/||mom||_2 per image')\n"
 "    ap.add_argument('--ti-grad', type=int, default=0, help='blur the gradient with a KxK Gaussian (sigma --sigma) before normalisation')\n"
 "    ap.add_argument('--sign-step', action='store_true', help='MI-FGSM: L1 (mean-abs) normalisation and sign step')\n"),
("    kern = gaussian_kernel(3, a.sigma, a.ksize, dev)\n",
 "    kern = gaussian_kernel(3, a.sigma, a.ksize, dev)\n"
 "    kern_ti = gaussian_kernel(3, a.sigma, a.ti_grad, dev) if a.ti_grad else None\n"),
("            g = g / (g.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-12)\n",
 "            if a.ti_grad:\n"
 "                g = F.conv2d(g, kern_ti, groups=3, padding='same')\n"
 "            if a.sign_step:\n"
 "                g = g / (g.abs().flatten(1).mean(dim=1).view(-1, 1, 1, 1) + 1e-12)\n"
 "            else:\n"
 "                g = g / (g.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-12)\n"),
("            new = torch.clamp(x0 + torch.clamp(adv.detach() + a.alpha * mom - x0, -a.eps, a.eps), 0, 1)\n",
 "            if a.sign_step:\n"
 "                stp = mom.sign()\n"
 "            elif a.mom_norm:\n"
 "                stp = mom / (mom.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-12)\n"
 "            else:\n"
 "                stp = mom\n"
 "            new = torch.clamp(x0 + torch.clamp(adv.detach() + a.alpha * stp - x0, -a.eps, a.eps), 0, 1)\n"),
]
for old, new in R:
    if s.count(old) != 1: sys.exit(f'!! anchor found {s.count(old)} times: {old.strip()[:70]}')
    s = s.replace(old, new)
open(dst, 'w').write(s); py_compile.compile(dst, doraise=True); print('written + compiled', dst)
