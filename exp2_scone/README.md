# La négation piège-t-elle les LLM ? Expérience sur ScoNe

Cette expérience cherche à savoir si un LLM raisonne moins bien quand une phrase contient une négation.

On donne deux phrases au modèle et on lui demande : si la première est vraie, la deuxième l'est-elle forcément ? Il répond *yes* ou *no*. Chaque paire de phrases existe en trois versions :

- **A, sans négation** : « L'homme a un chien », donc « l'homme a un mammifère ». Réponse : oui.
- **B, négation sans effet** : on ajoute « et ne boit pas de café » aux deux phrases. La réponse reste oui.
- **C, négation qui change la réponse** : « L'homme n'a pas de chien », donc « l'homme n'a pas de mammifère ». Réponse : non.

Notre hypothèse (H1) est que le modèle perd au moins 5 points de bonnes réponses entre A et C.

## Résultat

| Modèle | A | B | C | Écart A − C |
|---|---|---|---|---|
| Qwen2.5-1.5B | 81,3 % | 68,7 % | 39,8 % | 41,5 points |
| Qwen2.5-7B | 94,6 % | 85,7 % | 50,4 % | 44,2 points |
| RoBERTa-MNLI (point de comparaison) | 94,6 % | 94,4 % | 5,6 % | 89,0 points |

L'hypothèse est soutenue pour les deux LLM (p < 0,0001). Avec une autre formulation de la question, l'écart reste d'environ 43 points.

Attention au score de 50,4 % du 7B : sur C, il répond presque toujours « non », ce qui suffit pour obtenir environ 50 %.

![Bonnes réponses par version et écart entre A et C](resultats/figure_resultats.png)

## Les étapes du projet

1. **Récupérer les données.** Le notebook télécharge trois fichiers de ScoNe, un jeu de données construit pour tester la négation, et vérifie que ce sont les bons.
2. **Nettoyer.** On garde les paires où A et C ne diffèrent que par la négation, puis on enlève les doublons. Il reste 482 exemples par version pour l'analyse principale.
3. **Interroger les modèles.** Les deux Qwen répondent à la question, sans exemple et avec deux formulations. Toutes les réponses brutes sont enregistrées.
4. **Lire les réponses.** Chaque réponse est transformée en oui ou non. Une réponse qui n'est pas claire compte comme fausse.
5. **Mesurer l'écart.** On compare A et C, avec un test statistique et un intervalle de confiance.
6. **Vérifier.** On refait les calculs d'une autre façon et on teste si la conclusion tient quand on change les données gardées.
7. **Relire à la main.** Des fiches sont prêtes dans `resultats/verification_humaine/`. Elles ne sont pas encore remplies.

## Relancer le notebook

1. Copier le dossier `exp2_scone` à la racine de son Google Drive et le renommer `projet_negation_scone` (nom attendu par le notebook).
2. Ouvrir `negation_scone_final.ipynb` avec Google Colab.
3. Dans le menu Exécution, choisir « Modifier le type d'exécution », puis GPU T4.
4. Cliquer sur « Tout exécuter » et accepter l'accès à Google Drive.

Les réponses déjà enregistrées dans `resultats/` sont réutilisées : les modèles ne sont pas interrogés à nouveau. Pour tout refaire depuis zéro, renommer d'abord le dossier `resultats`.

Pour un essai rapide, mettre `ESSAI_RAPIDE = True` dans les réglages. Les résultats vont alors dans un dossier séparé, `resultats_essai`.

## Ce que contient le dossier

- `negation_scone_final.ipynb` : tout le code, les résultats et leur interprétation.
- `data/` : les fichiers de ScoNe et les exemples retenus après nettoyage (`groupes_scone.csv`).
- `resultats/` : les réponses brutes (`brut_...csv`), le tableau final (`tableau_rapport.csv`), la figure et les fiches de relecture.

## Limites

Les phrases de ScoNe se ressemblent beaucoup : l'analyse principale repose sur 34 modèles de phrase. Le résultat vaut pour ces phrases et ces deux Qwen, pas pour tous les LLM.

## Sources

Les données viennent de [ScoNe](https://github.com/selenashe/ScoNe), présenté dans [She et al., 2023](https://aclanthology.org/2023.acl-short.154). Le notebook a été écrit avec l'aide de Claude (Anthropic).
