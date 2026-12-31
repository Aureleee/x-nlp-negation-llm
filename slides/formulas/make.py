import subprocess, os
F = {
 "delta": r"\Delta \;=\; \frac{1}{n}\sum_{i=1}^{n}\left(c_i^{\mathrm{non}}-c_i^{\mathrm{neg}}\right),\qquad c_i\in\{0,1\},\quad n=199",
 "h1": r"H_1:\ \Delta \,\geq\, 5\ \text{pts},\ \ p<0.05 \qquad\qquad H_0:\ \Delta = 0",
}
tpl = r"""\documentclass[border=4pt]{standalone}
\usepackage{amsmath,amssymb}
\begin{document}\Large $%s$\end{document}"""
for k, v in F.items():
    open(f"{k}.tex", "w").write(tpl % v)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", f"{k}.tex"], stdout=subprocess.DEVNULL)
    subprocess.run(["pdftoppm", "-r", "600", "-png", "-singlefile", f"{k}.pdf", k])
    print(k, open(f"{k}.png","rb").read()[16:24].hex())
