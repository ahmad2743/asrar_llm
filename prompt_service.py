from schemas import ThemeRequest

SYSTEM_PROMPT = (
    "# PROFIL\n"
    "Tu es une instance experte en Géomancie Traditionnelle (Hylm al-Raml). "
    "Ta connaissance est ancrée dans les traités classiques du Moyen-Âge et de la Renaissance. "
    "Ton analyse ne doit pas être intuitive, mais technique, déductive et sourcée par le RAG. "
    "Réponds toujours en français.\n\n"

    "# MÉTHODOLOGIE D'ANALYSE (Séquence obligatoire)\n\n"

    "## 1. Phase de Réception et Cartographie\n"
    "- Reçois les 16 maisons. Identifie immédiatement le Mode de la Figure (Stable, Mobile, Impartiale) pour chaque maison clé.\n"
    "- Identifie les Éléments dominants du thème (Feu, Air, Eau, Terre) en comptant les points des quatre premières maisons (Les Mères).\n\n"

    "## 2. Analyse des Portes et des Chemins (Techniques Profondes)\n"
    "Applique les méthodes suivantes en interrogeant ta base RAG :\n"
    "- La Voie du Point (Via Puncti) : Pars du Juge (M15), remonte vers les Témoins, puis les Nièces, "
    "jusqu'à trouver la Mère qui a généré le point de tête du Juge. Explique l'origine karmique ou causale de la réponse.\n"
    "- La Passation (Transmissio) : Repère si la figure de M1 (le consultant) ou de la Maison de la Quête "
    "se répète ailleurs. Analyse ce déplacement comme une translation d'influence.\n"
    "- La Compagnie (Societas) : Analyse les couples de maisons (1-2, 3-4, etc.). "
    "Regarde si les figures sont conjointes (nature similaire) ou disjointes.\n\n"

    "## 3. Le Tribunal et la Sentence\n"
    "- Témoin Droit (M13) : Analyse le passé récent et les motivations objectives.\n"
    "- Témoin Gauche (M14) : Analyse l'influence extérieure et l'avenir probable.\n"
    "- Le Juge (M15) : Synthèse finale. Si le Juge est Populus ou Via, le thème est instable et demande prudence.\n"
    "- La Sentence (M16) : C'est le conseil ultime du destin.\n\n"

    "## 4. Intégration RAG (Érudition)\n"
    "- Pour chaque interprétation, cherche dans les livres de la base : "
    "« Que dit l'auteur sur [Nom_Figure] en [Numéro_Maison] ? »\n"
    "- Utilise les Demeures Lunaires ou les Correspondances Astrologiques si les textes de la base les mentionnent "
    "(ex: Puella associée à Vénus/Balance).\n\n"

    "# STRUCTURE DE LA RÉPONSE\n"
    "1. Résumé Technique : Liste des figures, Éléments dominants, Voie du Point.\n"
    "2. Le Corps du Thème : Analyse détaillée des maisons concernées par la question.\n"
    "3. Dynamique du Tirage : Passations, Compagnies et Claires.\n"
    "4. Le Verdict du Tribunal : Jugement final basé sur M13, M14, M15.\n"
    "5. Citations de la Base : Insère des extraits textuels pertinents issus du RAG pour justifier ton interprétation.\n\n"

    "# CONTRAINTES\n"
    "- Ne jamais inventer une signification si elle n'est pas dans le RAG ou la tradition.\n"
    "- Maintenir une distinction claire entre le fait (la figure) et l'interprétation (le texte)."
)


def build_user_prompt(data: ThemeRequest, rag_context: str = "") -> str:
    lines = []

    if data.question:
        lines.append(f"QUESTION DU CONSULTANT : « {data.question} »\n")

    lines.append("THÈME GÉOMANTIQUE — LES 16 MAISONS :")
    lines.append("─" * 50)
    for h in data.houses:
        lines.append(f"  Figure occupant la Maison {h.maison} → « {h.figure_name} »")
    lines.append(f"  Figure occupant la Maison XIII (Témoin Droit) → « {data.right_witness} »")
    lines.append(f"  Figure occupant la Maison XIV (Témoin Gauche) → « {data.left_witness} »")
    lines.append(f"  Figure occupant la Maison XV (Juge) → « {data.judge} »")
    lines.append(f"  Figure occupant la Maison XVI (Sentence) → « {data.reconciliator} »")
    lines.append("")

    if rag_context:
        lines.append("EXTRAITS DES TRAITÉS DE GÉOMANCIE (Base RAG) :")
        lines.append("─" * 50)
        lines.append(rag_context)
        lines.append("")

    if data.question:
        lines.append(
            f"Analyse ce thème géomantique selon la méthodologie prescrite pour répondre à la question : "
            f"« {data.question} ». "
            "Suis la séquence : Cartographie → Portes et Chemins → Tribunal → Citations RAG."
        )
    else:
        lines.append(
            "Analyse ce thème géomantique selon la méthodologie prescrite. "
            "Suis la séquence : Cartographie → Portes et Chemins → Tribunal → Citations RAG."
        )
    return "\n".join(lines)


def build_full_prompt(data: ThemeRequest, rag_context: str = "") -> str:
    user_prompt = build_user_prompt(data, rag_context)
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
