"""Build the human verification checklist (PDF) from the verification CSVs."""
import csv, json, random, glob, os, subprocess

def esc(s):
    s = s.replace("\\", r"\textbackslash{}")
    for a, b in [("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        s = s.replace(a, b)
    return s.replace("``", "''").replace("`", "'")

MODELS = {"Qwen__Qwen2.5-1.5B-Instruct": "Qwen", "HuggingFaceTB__SmolLM2-1.7B-Instruct": "SmolLM2"}
errors = []
for m, short in MODELS.items():
    for side, lab in [("negated", "avec nég."), ("non_negated", "sans nég.")]:
        for r in list(csv.reader(open(f"verification/errors_{side}_{m}.csv")))[1:]:
            errors.append({"id": r[0], "sentence": r[1], "gold": "positive" if r[2] == "1" else "negative",
                           "pred": r[3].strip(), "cat": r[4], "note": r[6], "model": short, "side": lab})
random.seed(0)
sample = random.sample(errors, 30)
for k, e in enumerate(sample, 1):
    e["k"] = k
json.dump([{k: e[k] for k in ("k", "id", "model", "side", "cat")} for e in sample],
          open("verification/checklist/blind_sample.json", "w"), indent=1)
code = {"model error": "M", "ambiguous": "A", "questionable gold": "Q"}

L = [r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=1.6cm]{geometry}
\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{lmodern,microtype,longtable,booktabs,array,hyperref,enumitem,xcolor}
\hypersetup{colorlinks=true,urlcolor=blue,linkcolor=black}
\setlength{\parindent}{0pt}\setlength{\parskip}{4pt}
\newcommand{\cbox}{\fbox{\rule{0pt}{8pt}\hspace{18pt}}}
\begin{document}
{\Large\bfseries Vérification humaine du projet NLP (groupe 24)}\\[3pt]
Négation et classification de sentiment zero-shot, SST-2. À remplir par Aurèle Habbard. Durée estimée : 45 min.

\textbf{Comment faire.} Tu lis chaque ligne et tu écris ta réponse dans la case. Les parties B à F montrent ce que Claude a déjà vérifié : tu confirmes (\textbf{oui}) ou pas (\textbf{non} + une note). La partie A est faite \textbf{à l'aveugle} : tu classes toi-même 30 erreurs sans voir l'avis de Claude, qui n'est donné qu'à la fin (annexe). Ne regarde pas l'annexe avant d'avoir fini la partie A. On compare ensuite les deux et on calcule l'accord (kappa de Cohen), ce que prévoit notre plan de vérification.

\section*{A. Classer 30 erreurs à l'aveugle (le plus important)}
Pour chaque phrase, le modèle s'est trompé. Écris une lettre dans la case :
\textbf{M} = erreur du modèle (le sentiment est clair et le modèle a faux) ;
\textbf{A} = phrase ambiguë (mitigée, ironique, on peut hésiter) ;
\textbf{Q} = label douteux (le label officiel SST-2 semble faux).

\renewcommand{\arraystretch}{1.25}
\begin{longtable}{>{\raggedleft}p{0.5cm} p{12.4cm} p{2.0cm} c}
\toprule \# & Phrase & label $\to$ prédit & M/A/Q\\ \midrule \endhead
"""]
for e in sample:
    L.append(f"{e['k']} & {esc(e['sentence'])} \\newline {{\\footnotesize\\color{{gray}}{e['model']}, {e['side']}, id {e['id']}}} & {e['gold'][:3]} $\\to$ {esc(e['pred'])[:3]} & \\cbox\\\\\n")
L.append(r"\bottomrule\end{longtable}")

# B negation filter
L.append(r"""\section*{B. Filtre de négation (60 phrases tirées au hasard)}
Le filtre dit \textbf{1} si la phrase contient un des 12 mots : not, no, never, n't, nothing, nobody, none, nor, neither, nowhere, without, cannot. Vérifie que c'est juste. Claude a trouvé 10/10 phrases filtrées correctes et 3 négations \emph{implicites} manquées (256, 408, 824), hors liste.
\begin{longtable}{>{\raggedleft}p{0.7cm} p{12.6cm} c c}
\toprule id & Phrase (mots trouvés) & filtre & OK ?\\ \midrule \endhead
""")
for r in list(csv.reader(open("verification/negation_filter_check.csv")))[1:]:
    cues = f" \\textbf{{[{esc(r[3])}]}}" if r[3] else ""
    note = f"\\newline {{\\footnotesize\\color{{gray}}Claude : {esc(r[5])}}}" if r[5] else ""
    L.append(f"{r[0]} & {esc(r[1])}{cues}{note} & {r[2]} & \\cbox\\\\\n")
L.append(r"\bottomrule\end{longtable}")

# C parser
L.append(r"""\section*{C. Parser des réponses (30 réponses par modèle)}
Une réponse vaut 1 si elle contient seulement « positive », 0 si seulement « negative », sinon elle est invalide. Les 60 réponses tirées au hasard sont toutes un seul mot :
\begin{center}\begin{tabular}{lccc}\toprule Modèle & « positive » $\to$ 1 & « negative » $\to$ 0 & autre\\ \midrule
""")
for m, short in MODELS.items():
    rows = list(csv.reader(open(f"verification/parser_check_{m}.csv")))[1:]
    p = sum(r[1].strip().lower() == "positive" for r in rows); n = sum(r[1].strip().lower() == "negative" for r in rows)
    L.append(f"{short} & {p} & {n} & {len(rows)-p-n}\\\\\n")
L.append(r"""\bottomrule\end{tabular}\end{center}
Sur les 796 réponses au total, il n'y a aucune réponse invalide. Pour vérifier toi-même : ouvre \texttt{results/raw/*.jsonl} et regarde le champ \texttt{raw\_answer} de quelques lignes. \quad D'accord ? \cbox
""")

# D stability
L.append(r"""\section*{D. Stabilité}
50 phrases tirées au hasard ont été relancées une 2\textsuperscript{e} fois à température 0. Résultat : 50/50 réponses identiques pour chaque modèle (fichiers \texttt{results/raw/rerun\_*.jsonl}, script \texttt{src/stability.py}). \quad D'accord ? \cbox
""")

# E numbers
nums = [("Phrases SST-2 validation / avec négation", "872 / 199", "src/make\\_checks.py"),
        ("Paires appariées / longueur exacte", "199 / 188", "README, rapport §3"),
        ("Qwen : accuracy avec / sans négation", "91.5\\% / 95.0\\%", "results/summary\\_Qwen*.json"),
        ("SmolLM2 : accuracy avec / sans négation", "81.4\\% / 83.9\\%", "results/summary\\_Smol*.json"),
        ("Écart [IC 95\\%], Qwen", "3.5 [$-$1.5 ; 8.5]", "summary\\_Qwen*.json"),
        ("Écart [IC 95\\%], SmolLM2", "2.5 [$-$3.5 ; 8.5]", "summary\\_Smol*.json"),
        ("p-value permutation / McNemar exact", "0.23 et 0.51 (les deux tests)", "rapport §4"),
        ("Sans les 11 paires à négation implicite", "3.2 (Qwen), 3.7 (SmolLM2), p = 0.31", "results/robustness.json"),
        ("Puissance pour un vrai écart de 5 / 8 pts", "0.45 / 0.88", "src/power.py"),
        ("SmolLM2 répond « negative »", "319 fois sur 398 (gold : 252)", "rapport §5"),
        ("Longueur moyenne avec / sans négation", "22.5 / 18.7 tokens", "rapport §1"),
        ("Part de phrases positives avec / sans négation", "37\\% / 55\\%", "rapport §1")]
L.append(r"""\section*{E. Chiffres du rapport}
Chaque chiffre a été calculé par le code. Coche si tu retrouves la même valeur dans le fichier indiqué.
\begin{longtable}{p{6.3cm} p{5.2cm} p{4.2cm} c}\toprule Chiffre & Valeur & Où le vérifier & OK ?\\ \midrule \endhead
""")
for a, b, c in nums:
    L.append(f"{a} & {b} & \\texttt{{\\footnotesize {c}}} & \\cbox\\\\\n")
L.append(r"\bottomrule\end{longtable}")

# F pipeline errors + refs
L.append(r"""\section*{F. Erreurs trouvées dans le code et références}
Les 4 erreurs décrites au §4 du rapport. Lis chaque correction et confirme qu'elle te paraît juste.
\begin{longtable}{p{7.5cm} p{7.8cm} c}\toprule Erreur & Correction et vérification & OK ?\\ \midrule \endhead
Les 50 phrases du test de stabilité étaient tirées parmi les 872, alors que seules les 398 phrases des paires avaient tourné. & Retirées parmi les 398 ; le script redonne la même liste ; relance 50/50 identiques. & \cbox\\
Le résumé donnait une accuracy « non appariée » identique à l'appariée (les autres phrases n'avaient jamais tourné). & Champ supprimé. & \cbox\\
Relancer l'analyse écrasait les fichiers d'annotation. & Le script n'écrase plus un fichier existant ; annotations vérifiées après relance. & \cbox\\
Le modèle en float32 manquait de mémoire. & Passage en bfloat16, signalé comme écart au plan. & \cbox\\
\bottomrule\end{longtable}
\textbf{Références} : ouvre chaque lien et vérifie que le papier existe et dit bien ce qu'on lui fait dire dans le rapport.
\begin{longtable}{p{10.5cm} p{4.8cm} c}\toprule Papier & Ce qu'on lui attribue & OK ?\\ \midrule \endhead
Wang et al., \href{https://arxiv.org/abs/2304.04339}{arXiv:2304.04339} (avril 2023) & sous-ensemble négation de SST-2, ChatGPT plus robuste que BERT & \cbox\\
Truong et al., \href{https://arxiv.org/abs/2306.08189}{arXiv:2306.08189} (*SEM 2023) & LLM peu sensibles à la négation & \cbox\\
García-Ferrero et al., \href{https://arxiv.org/abs/2310.15941}{arXiv:2310.15941} (EMNLP 2023) & benchmark négation, indices superficiels & \cbox\\
Ravichander et al., \href{https://arxiv.org/abs/2211.00295}{arXiv:2211.00295} (EMNLP 2022) & CondaQA, jeu de données sur la négation & \cbox\\
Qwen Team, \href{https://arxiv.org/abs/2412.15115}{arXiv:2412.15115} (déc. 2024) & rapport technique Qwen2.5 & \cbox\\
Ben Allal et al., \href{https://arxiv.org/abs/2502.02737}{arXiv:2502.02737} (fév. 2025) & papier SmolLM2 & \cbox\\
Socher et al., EMNLP 2013 & SST & \cbox\\
\bottomrule\end{longtable}

\section*{Après}
Envoie-moi tes lettres de la partie A (par exemple « 1 M, 2 A, 3 M… ») et les « non » des autres parties. Je calcule l'accord, je mets à jour le rapport et l'AI-use statement pour dire que la vérification a été faite par toi.

\newpage
\section*{Annexe : avis de Claude sur la partie A (à lire après)}
\begin{longtable}{>{\raggedleft}p{0.5cm} c p{13.3cm}}\toprule \# & Claude & Justification\\ \midrule \endhead
""")
for e in sample:
    L.append(f"{e['k']} & {code[e['cat']]} & {esc(e['note'])}\\\\\n")
L.append(r"\bottomrule\end{longtable}\end{document}")
open("verification/checklist/checklist.tex", "w").write("".join(L))
print("ok", len(errors), "errors, sample", len(sample))
