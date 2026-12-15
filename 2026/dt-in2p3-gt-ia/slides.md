class: cover

# GT IA pour la conception à l'IN2P3

.grade[Réunion des directeurs techniques IN2P3, 15 décembre 2026]

.meta[**Alexandre Boucaud** <a class="ico" href="https://aboucaud.github.io" target="_blank"><i class="fa-solid fa-globe"></i></a><a class="ico" href="https://github.com/aboucaud" target="_blank"><i class="fa-brands fa-github"></i></a> (APC)<br>

membres du GT : Thomas Vuillaume (LAPP), Julien Bettane, Matthieu Brière, Julien Michaud (IJCLab), <br>Frédéric Druillole (LP2IB), Kevin Arnaud (CPPM), Mathieu Walter (CC-IN2P3)]

???
Déclinaison pour les DT de l'exposé des JI (23 novembre 2026, 2026/ji-gt-ia4dev).
Fil conducteur : ce qui change, ce que disent les agents des labos (sondage), ce que fait le GT, et ce qu'on peut faire ensemble à l'échelle des laboratoires.
Viser 15 min de présentation, le reste en discussion.

---

# Les trois axes du GT

.kicker[Un sujet en constante évolution : chaque nouveau modèle change ce qui est possible, le travail du GT s'inscrit dans la durée]

<div class="piliers">
<div><span class="n">Axe 1 - État des lieux</span><p>Établir un état des lieux des usages dans l'institut.</p></div>
<div><span class="n">Axe 2 - Actions institutionnelles</span><p>Recommander des actions à l'institut et aux laboratoires.</p></div>
<div><span class="n">Axe 3 - Diffusion</span><p>Diffuser et transmettre les savoir-faire.</p></div>
</div>

.note[Mandaté par **Rémi Cornat** en octobre 2026]

???
Insister : le domaine bouge très vite (modèles, offres, cadre institutionnel). Pas un rapport ponctuel, mais un suivi continu pour apporter de la lisibilité.
Fil du deck : axe 1 (sondages, dérogation CNRS), axe 2 (Emmy, mutualisation de l'inférence), axe 3 (veille, portail, formations), puis pistes pour les laboratoires.

---

# Des sondages pour mesurer les usages

.axe[Axe 1 · État des lieux des usages]

<div class="piliers">
<div><span class="n">Général</span><h4>Sondage IA générative IN2P3</h4><p>Novembre 2026, tous statuts : <b>926 réponses</b>.<br>Rapport prévu février 2027.</p></div>
<div><span class="n">Électronique</span><h4>Réseau EL2I</h4><p>Sondage spécialisé : <b>42 réponses</b> sur 200.<br><b>15 %</b> utilisent l'IA dans leur conception électronique, à différents niveaux.</p></div>
<div><span class="n">Mécanique</span><h4>Réseau Méca2I</h4><p>Sondage spécialisé : <b>53 réponses</b> sur 146.<br><b>56 %</b> utilisent l'IA, dont <b>79 %</b> une IA commerciale, dans différents domaines.</p></div>
</div>

.note[Taux de réponse plus faible dans les sondages spécialisés des réseaux métiers (20 % pour l'EL2I, 36 % pour le Méca2I).]

???
EL2I (électronique) : 42 réponses sur 200 possibles (20 %) ; 15 % utilisent l'IA dans leur conception électronique, à différents niveaux.
Méca2I (mécanique) : 53 réponses sur 146 (effectif 2025, Mathieu W a peut-être un chiffre à jour), soit environ 36 % ; 56 % utilisent l'IA, dont 79 % une IA commerciale, dans différents domaines.
Méca2I : plus de 220 comptes 3DExperience.
Méca2I : rencontre avec Dassault Systèmes le 12 janvier 2027 au sujet d'une IA générative dans CATIA. IA hébergée par DS, accessible en mode hybride avec notre installation sur site ; pour la mise en plan et l'aide à la conception.
Sondage général : clos le 25 novembre 2026, N = 926.

---

# De l'IA qui répond à l'IA qui agit

.axe[Axe 1 · État des lieux des usages]

.cols-even[
.col[
#### IA générative → IA agentique

.bilan[
.etape[.t[Assistant] Répond à une question, produit texte, code ou image. L'humain reprend, vérifie, exécute]
.etape[.t[Agent] Le même modèle, outillé : lit et écrit des fichiers, lance des commandes, consulte le web]
.apres[.t[Boucle] Planifie, agit, observe le résultat, corrige, jusqu'à la tâche terminée]
]
]
.col[
#### Du « faire » au « faire faire »

.bilan[
.etape[.t[Spécifier] Décrire précisément ce qui est attendu et le contexte]
.etape[.t[Déléguer] Confier la tâche à un agent outillé]
.apres[.t[Vérifier] Relire, tester, assumer le résultat]
]

.note[Risques type *vibe coding* : code non maîtrisé, dette technique, sécurité, résultats scientifiques fragiles.]
]
]

???
Message pour les DT : le métier se déplace vers la spécification, la délégation et la vérification. C'est une question de compétences, d'encadrement et d'outillage, pas seulement d'outils.
Ce ne sont pas forcément les développeurs les plus impactés.
Contre-exemple utile : PyBot (Hugging Face), chatbot en Python pur écrit par plus de 1 000 agents, l'agentique au service d'un logiciel déterministe et auditable. https://github.com/huggingface/pybot


---

# Une échelle des usages (utilisée dans le sondage)

.axe[Axe 1 · État des lieux des usages]

<div class="synthese niveaux">
<div class="h">Niveau</div><div class="h">Usage</div><div class="h">Pour un développeur</div>
<div class="e">1</div><div><b>Interroge</b> un assistant conversationnel et reprend soi-même les réponses</div><div>Question à Emmy, Le Chat, ChatGPT, Claude</div>
<div class="e">2</div><div><b>IA intégrée aux outils</b>, avec le contexte de travail, guidée pas à pas</div><div>Complétion dans l'IDE</div>
<div class="e">3</div><div><b>Confie une tâche complète</b> à un agent, puis vérifie le résultat</div><div>Agent de code sur un dépôt</div>
<div class="e">4</div><div><b>Orchestre</b> un ou plusieurs agents, en continu ou en parallèle</div><div>Agents multiples outillés par MCP</div>
</div>

???
Grille de lecture pour les résultats qui suivent. Le sondage ajoute −1 (opposé par principe) et 0 (n'utilise pas).

---

# Sondage : niveau d'usage par BAP

.axe[Axe 1 · État des lieux des usages]

<div class="figure crop illus" style="--w:90%"><img src="img/dt_02_b1_usage.png" alt="Niveau d'usage de l'IA générative, de −1 à 4, par BAP et par statut"></div>

???
Sondage IA générative IN2P3, clos le 25 novembre 2026, N = 926 réponses (chiffres définitifs).
BAP E (n = 138) : 17 % au niveau 3, 7 % au niveau 4, soit 24 % qui délèguent à des agents. 16 % au niveau 2.
BAP C (n = 242) : 62 % au niveau 1, 8 % au niveau 3.
Fonctions support, BAP F, G, J (n = 51) : 24 % n'utilisent pas, 61 % au niveau 1. Effectif faible.
ITA / BIATSS ensemble (n = 442) : 57 % au niveau 1.
Doctorants, postdocs, stagiaires (n = 153) : 14 % opposés par principe, la part la plus forte.

---

# Sondage : moyens d'accès par BAP

.axe[Axe 1 · État des lieux des usages]

<div class="figure crop illus" style="--w:90%"><img src="img/dt_10_c3_acces_par_bap.png" alt="Moyens d'accès à l'IA générative, par BAP et pour les non-ITA"></div>

???
Emmy (CNRS) : 71 % BAP E, 61 % BAP C, 59 % BAP F, G, J, mais 31 % des non-ITA (chercheurs, doctorants…).
Versions gratuites commerciales : 63 % BAP C, 41 % BAP E, 49 % F, G, J, 57 % non-ITA.
Payé de sa poche : 18 % BAP C, 24 % BAP E, 14 % F, G, J, 34 % non-ITA.
Payé par l'institution : 2 à 6 % selon les groupes.
Les BAP E s'outillent aussi eux-mêmes : service public mutualisé (Albert, ILaaS) 29 %, modèle local sur le poste 17 %, modèle sur un serveur du labo 13 %.
Transition : les accès « payés de ma poche » sont précisément les offres personnelles que le message aux DU exclut (slides suivantes). L'institution ne paie que 2 à 6 % des accès.
Barres : IC 95 %. BAP C n = 192, BAP E n = 119, BAP F, G, J n = 37, non-ITA n = 408.

---

# Dérogation CNRS : offres Anthropic et OpenAI

.axe[Axe 1 · État des lieux des usages]

.kicker[Message de la direction de l'IN2P3 aux directeurs d'unité]

.bilan[
.etape[.t[Périmètre] « Une activité de recherche » au sens large : toute utilisation qui concourt à une activité de recherche menée par un agent employé par le CNRS]
.etape[.t[Souscription] Par carte achat, sous la responsabilité directe du DU. Recommandation forte : la carte achat du DU, qui impute ou non sur les dotations projets]
.etape[.t[Gestion] Un responsable du compte principal, qui fournit et peut révoquer les comptes utilisateurs]
.apres[.t[Suivi] **Tenir une liste à jour des comptes !**]
]

???
Texte du message de la direction de l'IN2P3 aux DU :
« La note CNRS précise que l'usage d'offres dérogatoires est limité à "une activité de recherche". Nous comprenons qu'il s'agit d'une définition au sens large : toute utilisation qui concourt à la réalisation d'une activité de recherche menée par tout agent employé par le CNRS.
La souscription de ces offres n'est, a priori, possible que via une carte achat (et, dérogatoirement là aussi, leur renouvellement) sous la responsabilité directe du DU. Nous recommandons fortement de n'utiliser que la carte achat du DU. À lui ensuite d'imputer ou non ces dépenses sur les dotations projets. Les comptes d'accès ainsi souscrits doivent faire l'objet d'un suivi précis et à jour via l'identification d'un responsable du compte principal qui fournit ensuite et peut révoquer des comptes utilisateurs. Tenez une liste à jour des comptes ! »

---

# Dérogation CNRS : sécurité des données

.axe[Axe 1 · État des lieux des usages]

.cols-even[
.col[
#### Autorisé

- Emmy (CNRS)
- Offres **Team** ou **Entreprise** de Claude et ChatGPT, dans le cadre de la dérogation
]
.col[
#### Non autorisé

- Versions **personnelles**, gratuites ou payantes, de ces mêmes outils
- Tout outil d'IA hors du cadre défini, sur un poste professionnel
]
]

.note[« La dérogation ne légitime pas l'usage de ces offres personnelles qui posent des problèmes de sécurité, car elles ne garantissent pas la non-utilisation des données de l'utilisateur pour l'entraînement. »]

???
Texte du message de la direction de l'IN2P3 aux DU :
« Avec l'existence de l'extension de l'offre CNRS, il est encore moins admissible que les agents continuent d'utiliser sur leur poste de travail professionnel un outil d'IA hors du cadre défini. En particulier, ce n'est pas parce que les offres Claude et ChatGPT sont validées comme offre dérogatoire que l'utilisation des versions personnelles gratuites ou payantes est autorisée. Seules les offres Team ou Entreprise le sont.
La dérogation ne légitime pas l'usage de ces offres personnelles qui posent des problèmes de sécurité, car elles ne garantissent pas la non-utilisation des données de l'utilisateur pour l'entraînement. »
Lien avec le sondage : 14 à 34 % paient un service commercial de leur poche, 41 à 63 % utilisent des versions gratuites.

---

# Emmy : à retester

.axe[Axe 2 · Recommander des actions institutionnelles]

.cols-even[
.col[
#### Ce qui a changé

.bilan[
.etape[.t[Le modèle] Le modèle derrière Emmy a nettement évolué depuis deux mois]
.apres[.t[L'API] Mistral va ouvrir l'API aux personnels CNRS : usage dans les outils (niveau 2) et par des agents (niveaux 3 et 4)]
]
]
.col[
#### Le message

.note[Celles et ceux qui ont été déçus par Emmy devraient **commencer par le retester**.]

Emmy est déjà le premier accès des ITA : 59 à 71 % selon les BAP.
]
]

???
Sondage (slide 7) : Emmy 71 % BAP E, 61 % BAP C, 59 % BAP F, G, J, 31 % des non-ITA.
Pas de date d'ouverture de l'API à annoncer sans confirmation.

---

# Recommandation : mutualiser l'inférence

.axe[Axe 2 · Recommander des actions institutionnelles]

.cols-even[
.col[
#### Ce que nous recommandons

.bilan[
.etape[.t[Fédération ILaaS] Participer à la fédération ILaaS de l'ESR]
.etape[.t[Hébergement] Héberger le matériel au CC-IN2P3, partenariat en cours d'étude]
.apres[.t[Mutualisation] Mutualiser les ressources GPU d'inférence de l'IN2P3]
]
]
.col[
#### Pourquoi

- **Collègues universitaires** : ne pas les distinguer, pour la majeure partie des usages
- **Souveraineté**
- **Sécurité** des systèmes

<div class="figure illus" style="--h:3.2em; margin-top:0.8em"><img src="img/ilaas.png" alt="Logo ILaaS, Infrastructure d'IA mutualisée"></div>
]
]

.note[Perspective : une offre d'inférence spécialisée pour la recherche, souveraine, à l'échelle nationale voire internationale.]

???
Groupe de travail au CC-IN2P3 : Benoit Delaunay, Sébastien Gadrat, Bernard Chambon, Sylvain Reynaud. Partenariat à l'étude, éventuellement à porter jusqu'au CNRS.
Sondage : 29 % des BAP E passent déjà par un service public mutualisé (Albert, ILaaS), 13 % par un modèle sur un serveur du labo.
Pas de calendrier à annoncer sans confirmation.

---

# Veille et portail d'accès

.axe[Axe 3 · Diffuser et transmettre les savoir-faire]

<div class="piliers">
<div><span class="n">Veille</span><h4>Une ligne de crête en mouvement</h4><p>Suivre les usages qui nécessitent encore des modèles commerciaux. Chaque nouveau modèle apporte de nouvelles capacités, il faut s'adapter.</p></div>
<div><span class="n">Portail</span><h4>Outils et guides</h4><p>Un portail d'accès aux outils utilisables et à leurs guides d'utilisation, en préparation.</p><p class="muted lien"><a href="https://machine-learning.pages.in2p3.fr/guide-ia/">machine-learning.pages.in2p3.fr/guide-ia</a></p></div>
<div><span class="n">Glossaire</span><h4>ML & IA agentique</h4><p>Issu de l'école LaboBots, un vocabulaire commun.</p><p class="muted lien"><a href="https://aissai.pages.in2p3.fr/labobots/ai-glossary/">aissai.pages.in2p3.fr/labobots/ai-glossary</a></p></div>
</div>

???
Veille : la frontière entre ce que couvrent les offres souveraines (Emmy, ILaaS) et ce qui demande un modèle commercial se déplace à chaque sortie de modèle. Le GT réévalue en continu.
Guide : rédigé par Thomas Vuillaume, base du futur portail.

---

# Se former - exemple du développement logiciel

.axe[Axe 3 · Diffuser et transmettre les savoir-faire]

.cols-even[
.col[
#### En 2026

.bilan[
.etape[.t[École thématique LaboBots] Sept.-oct., Centre AISSAI du CNRS : serveur local, modèles ouverts, RAG, agents]
.apres[.t[ANF IA4Dev] Octobre, orientée agentique : le « harnais » d'un agent de code]
]
.muted.lien[LaboBots : [programme](https://indico.ijclab.in2p3.fr/event/13661/) · [supports de TP](https://gitlab.in2p3.fr/aissai/labobots)<br>
ANF IA4Dev : [github.com/AI-for-dev](https://github.com/AI-for-dev)]
]
.col[
#### À venir

.bilan[
.etape[.t[GT Formation de DevLOG] Une journée de formation généraliste pour le développement en avril 2027]
.etape[.t[Fidle] Une formation en ligne avec cours dédié à l'IA agentique en construction]
.apres[.t[Nouvelles formations] Générales et spécialisées par métier]
]
.muted.lien[Fidle : [fidle.cnrs.fr](https://fidle.cnrs.fr)]
]
]

???
LaboBots : 29 sept. - 2 oct. 2026. https://indico.ijclab.in2p3.fr/event/13661/
ANF IA4Dev : 19-22 oct. 2026, cours Hands-on Harness. https://github.com/AI-for-dev
Journée DevLOG : pas de date fixée. Fidle : https://fidle.cnrs.fr

---

# Message aux laboratoires

<div class="synthese niveaux">
<div class="h"></div><div class="h">Piste</div><div class="h">Concrètement</div>
<div class="e">1</div><div><b>En parler ouvertement</b> dans les équipes et services</div><div>Impact sur le travail, les objectifs, l'évolution du métier</div>
<div class="e">2</div><div><b>Retester</b> Emmy et <b>relayer</b></div><div>Portail, guides, formations</div>
<div class="e">3</div><div><b>Encadrer</b> les comptes dérogatoires</div><div>Carte achat du DU, responsable de compte, liste à jour</div>
<div class="e">4</div><div><b>Sortir</b> des offres personnelles</div><div>Sur les postes professionnels, seules les offres autorisées</div>
<div class="e">5</div><div><b>Recenser</b> les capacités d'inférence (GPUs)</div><div>En vue d'un hébergement mutualisé au CC-IN2P3</div>
<!-- <div class="e">6</div><div><b>Participer</b> au GT</div><div>Un ou une correspondante par laboratoire ?</div> -->
</div>

.note[**De nombreux métiers vont évoluer et beaucoup en ont peur.** En parler ouvertement reste la meilleure façon de garder la main sur cette évolution et de l'adapter à nos besoins, plutôt que l'inverse. Penser aux entretiens annuels par ex.]

???
Point à appuyer : en parler ouvertement au sein des équipes et des services. De nombreux métiers vont évoluer et beaucoup de gens ont peur de l'impact.
En parler, c'est garder un certain contrôle sur l'évolution et l'adapter à nos besoins plutôt que l'inverse. Leviers existants : entretiens annuels, fiches de poste, objectifs.
Vos retours nous intéressent : besoins, initiatives locales, contraintes.
Pistes à discuter, rien n'est acté.
Correspondant par labo : proposition ouverte.

---

# Les prochaines étapes du GT

.cols-even[
.col[
#### Au sein du GT

.bilan[
.etape[.t[Sondages] Rapports à partir de début 2027]
.etape[.t[Expérimentations métiers] Les suivre, par ex. en électronique : conception de cartes, gestion de projet en cycle en V ;<br>en mécanique : IA générative dans CATIA (rencontre avec Dassault Systèmes le 12 janvier 2027)]
.etape[.t[Inférence mutualisée] Instruire le partenariat ILaaS avec le CC-IN2P3]
.apres[.t[Lisibilité dans la durée] Une stratégie évolutive pour l'IN2P3]
]
]
.col[
#### Accompagner le changement

.bilan[
.etape[.t[Formation] Générale et spécialisée par métier]
.etape[.t[Groupes de discussion] *Focus groups* au sein des métiers]
.apres[.t[Politique portée par la hiérarchie] Dans chaque laboratoire]
]

.note[**Objectif** : avancer ensemble, réduire les disparités actuelles entre développements avec et sans IA, et converger vers des pratiques communes.]
]
]

???
Sondages : rapport sur le sondage général début 2027, peut-être avant pour certains sondages spécialisés.
Organisation : structurer le groupe de travail et son mode de fonctionnement.
Suivi des offres : Emmy API, ILaaS, dérogation. Besoins, budgets et offres de services évoluent vite : l'objectif de lisibilité suppose un suivi dans la durée.
Expérimentations électronique (retour du réseau EL2I) : conception de cartes par IA (schéma et routage), gestion de projet (cycle de développement et remontée de cycle en V).
Expérimentations mécanique (retour du réseau Méca2I) : rencontre avec Dassault Systèmes le 12 janvier 2027 sur une IA générative dans CATIA, hébergée par DS en mode hybride avec l'installation sur site, pour la mise en plan et l'aide à la conception.
Accompagner le changement : associer formation, groupes de discussion (focus groups) et une politique portée par les hiérarchiques de chaque laboratoire. Prolonge la piste « En parler ouvertement » de la slide précédente.
