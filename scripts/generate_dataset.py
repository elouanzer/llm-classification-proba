"""Generate a reproducible synthetic dataset of French customer e-mails.

Eight single-label categories, chosen to exercise the probability computation:

* common prefixes: ``facturation_erreur`` / ``facturation_relance``;
* a label that is a prefix of another: ``livraison`` / ``livraison_retard``;
* deliberately ambiguous e-mails (two intents, the label is the *main* one), so that the
  probabilities have something to show.

Outputs (paths relative to the repository root):

* ``data/processed/emails.csv`` - full dataset, columns ``id,text,label`` (git-ignored);
* ``data/processed/emails_sample.csv`` - small stratified sample (versioned);
* ``data/processed/emails_labels.json`` - label definitions for the prompt (versioned).

Usage::

    uv run python scripts/generate_dataset.py [--n 400] [--seed 42]
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "processed"

LABELS: dict[str, tuple[str, str]] = {
    "facturation_erreur": (
        "Erreur de facturation",
        "The invoice or the amount charged is wrong (double charge, wrong price, unknown fee).",
    ),
    "facturation_relance": (
        "Relance / impayé",
        "Payment reminders, unpaid invoices, payment deadlines or payment plans.",
    ),
    "livraison": (
        "Livraison",
        "Questions about delivery: tracking, delivery address, options, pick-up point "
        "(no complaint about a delay).",
    ),
    "livraison_retard": (
        "Retard de livraison",
        "The parcel is late or has not arrived by the announced date.",
    ),
    "remboursement": (
        "Remboursement",
        "Refund or return request, or follow-up of a refund.",
    ),
    "resiliation": (
        "Résiliation",
        "The customer wants to cancel a subscription or close the account.",
    ),
    "support_technique": (
        "Support technique",
        "Technical problem with the website, the mobile app, a device or the service.",
    ),
    "modification_compte": (
        "Modification du compte",
        "Change of personal data: e-mail, phone, postal address, password, bank details.",
    ),
}

TASK_DESCRIPTION = (
    "Classify the customer e-mail (written in French) into exactly one category, "
    "according to the main request of the customer."
)

# ----------------------------------------------------------------------------- slots
FIRST_NAMES = [
    "Camille",
    "Julien",
    "Sophie",
    "Nicolas",
    "Léa",
    "Thomas",
    "Chloé",
    "Antoine",
    "Manon",
    "Hugo",
    "Inès",
    "Lucas",
    "Sarah",
    "Mathieu",
    "Émilie",
    "Karim",
    "Nathalie",
    "Pierre",
    "Aïcha",
    "Gaëlle",
    "Yann",
    "Océane",
    "Bruno",
    "Fatima",
]
LAST_NAMES = [
    "Martin",
    "Bernard",
    "Dubois",
    "Durand",
    "Lefebvre",
    "Moreau",
    "Laurent",
    "Garcia",
    "Roux",
    "Fournier",
    "Morel",
    "Girard",
    "Mercier",
    "Bonnet",
    "Le Gall",
    "Benali",
]
PRODUCTS = [
    "aspirateur robot",
    "cafetière",
    "casque audio",
    "lot de serviettes",
    "chaise de bureau",
    "smartphone",
    "imprimante",
    "paire de baskets",
    "lampe de chevet",
    "machine à pain",
    "trottinette électrique",
    "tablette",
    "matelas",
    "jeu de société",
]
SUBSCRIPTIONS = ["abonnement Premium", "forfait mensuel", "abonnement Famille", "offre Essentiel"]
MONTHS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "septembre", "octobre"]
CITIES = ["Lyon", "Nantes", "Lille", "Bordeaux", "Rennes", "Toulouse", "Strasbourg", "Brest"]
CARRIERS = ["Colissimo", "Chronopost", "le transporteur", "Mondial Relay", "DPD"]
DEVICES = [
    "l'application mobile",
    "le site",
    "l'appli Android",
    "l'appli iPhone",
    "l'espace client",
]

GREETINGS = [
    "Bonjour,",
    "Bonjour,",
    "Bonjour Madame, Monsieur,",
    "Hello,",
    "Bonsoir,",
    "",
    "Madame, Monsieur,",
]
CLOSINGS = [
    "Cordialement,",
    "Merci d'avance,",
    "Bien à vous,",
    "Merci de votre retour rapide.",
    "Bonne journée,",
    "Dans l'attente de votre réponse,",
    "",
    "Salutations,",
]

# ----------------------------------------------------------------------------- templates
TEMPLATES: dict[str, list[str]] = {
    "facturation_erreur": [
        "J'ai été débité deux fois de {montant} € pour la commande {commande}. Pouvez-vous corriger ?",
        "Ma facture du mois de {mois} indique {montant} € alors que mon {abonnement} coûte normalement {montant2} €.",
        "Il y a une erreur sur ma facture {facture} : des frais de {montant2} € que je ne reconnais pas.",
        "Le prix facturé pour mon {produit} ne correspond pas au prix affiché sur le site ({montant2} € au lieu de {montant} €).",
        "Vous m'avez facturé une option que je n'ai jamais souscrite sur mon {abonnement}.",
        "La TVA appliquée sur la facture {facture} me semble incorrecte, le total est faux.",
        "Je constate un prélèvement de {montant} € sur mon compte alors que j'avais une remise de 20 %. Merci de rectifier la facture.",
        "Ma facture mentionne deux {produit} alors que je n'en ai commandé qu'un.",
        "Erreur de montant sur la facture {facture} : la réduction fidélité n'a pas été appliquée.",
        "Pourquoi ma facture de {mois} est-elle deux fois plus élevée que d'habitude ? Il doit y avoir une erreur.",
        "On m'a facturé les frais de port alors que la livraison était annoncée gratuite.",
        "Le nom et l'adresse sur la facture {facture} sont ceux d'un autre client, et le montant est faux.",
    ],
    "facturation_relance": [
        "J'ai reçu une relance pour la facture {facture} de {montant} €. Je vais régler cette semaine, est-ce possible ?",
        "Pouvez-vous m'accorder un délai de paiement pour ma facture de {mois} ? Je rencontre des difficultés passagères.",
        "Je souhaite payer ma facture impayée {facture} en trois fois, est-ce envisageable ?",
        "Suite à votre deuxième relance, je vous informe que le virement de {montant} € a été fait ce matin.",
        "Quelle est la date limite de paiement de la facture {facture} ? Je ne voudrais pas de pénalités.",
        "J'ai oublié de payer ma facture de {mois}, comment puis-je régulariser rapidement ?",
        "Votre mise en demeure m'inquiète : quelles sont les pénalités de retard prévues ?",
        "Mon prélèvement a été rejeté ce mois-ci, comment puis-je payer les {montant} € restants ?",
        "Je viens de recevoir un avis d'impayé. Pouvez-vous m'envoyer un lien de paiement ?",
        "Est-il possible de mettre en place un échéancier pour les {montant} € que je dois ?",
        "Pourriez-vous suspendre les relances le temps que mon paiement soit traité ?",
    ],
    "livraison": [
        "Est-il possible de faire livrer ma commande {commande} en point relais plutôt qu'à domicile ?",
        "Comment suivre la livraison de mon {produit} ? Je n'ai pas reçu de numéro de suivi.",
        "Je voudrais changer l'adresse de livraison de la commande {commande} : j'ai déménagé à {ville}.",
        "Livrez-vous à {ville} le samedi ? Je ne suis pas disponible en semaine.",
        "Quels sont les délais de livraison habituels pour un {produit} ?",
        "Puis-je choisir un créneau horaire pour la livraison de ma commande {commande} ?",
        "Mon voisin peut-il réceptionner le colis à ma place ?",
        "La livraison express est-elle disponible pour la commande {commande} ?",
        "Le colis sera-t-il livré par {transporteur} ? J'aimerais savoir si je dois être présent.",
        "Est-ce que je peux ajouter des instructions pour le livreur (code de porte, étage) ?",
        "Je pars en vacances, pouvez-vous décaler la livraison de ma commande {commande} ?",
    ],
    "livraison_retard": [
        "Ma commande {commande} devait arriver le {jour} {mois} et je n'ai toujours rien reçu.",
        "Cela fait {jours} jours que j'attends mon {produit}, le suivi n'a pas bougé depuis une semaine.",
        "Le colis est indiqué « en cours d'acheminement » depuis {jours} jours, que se passe-t-il ?",
        "La date de livraison de la commande {commande} a encore été repoussée, c'est la troisième fois.",
        "Toujours pas de nouvelles de mon {produit} commandé il y a {jours} jours.",
        "{transporteur} annonçait une livraison hier mais personne n'est passé et le colis n'est pas arrivé.",
        "Je devais recevoir ma commande avant le {jour} {mois} pour un anniversaire, elle est en retard.",
        "Le délai de livraison annoncé est largement dépassé pour la commande {commande}.",
        "Mon colis semble bloqué au centre de tri depuis {jours} jours.",
        "Pourquoi ma commande {commande} met-elle autant de temps à arriver ?",
        "J'attends toujours le {produit} ; le site indiquait 48 h et cela fait {jours} jours.",
    ],
    "remboursement": [
        "Je souhaite retourner mon {produit} et être remboursé, il ne me convient pas.",
        "J'ai renvoyé la commande {commande} il y a {jours} jours et je n'ai toujours pas été remboursé.",
        "Le {produit} est arrivé cassé, je demande le remboursement intégral.",
        "Pouvez-vous me rembourser les {montant} € de ma commande annulée {commande} ?",
        "Où en est mon remboursement ? Vous m'aviez annoncé un délai de 5 jours.",
        "Comment obtenir une étiquette de retour pour mon {produit} ?",
        "J'exerce mon droit de rétractation pour la commande {commande} et demande le remboursement.",
        "Le remboursement reçu est de {montant2} € au lieu de {montant} €, il manque une partie.",
        "Je voudrais un avoir ou un remboursement pour l'article manquant dans mon colis.",
        "Mon {produit} ne fonctionne plus après une semaine, je souhaite un remboursement plutôt qu'un échange.",
        "Merci de rembourser les frais de livraison, la commande {commande} a été annulée.",
    ],
    "resiliation": [
        "Je souhaite résilier mon {abonnement} à la fin du mois.",
        "Merci de procéder à la clôture de mon compte et de supprimer mes données.",
        "Comment mettre fin à mon {abonnement} ? Je ne trouve pas l'option dans l'espace client.",
        "Je déménage à l'étranger et voudrais résilier mon contrat sans frais.",
        "Veuillez prendre en compte ma demande de résiliation de l'{abonnement} à compter du {jour} {mois}.",
        "Je ne souhaite pas que mon {abonnement} soit reconduit, merci de l'arrêter.",
        "Je n'utilise plus votre service, je veux me désabonner définitivement.",
        "Quel est le préavis pour résilier mon {abonnement} ?",
        "Suite à la hausse de prix, je résilie mon {abonnement}.",
        "Je vous confirme ma volonté de mettre un terme à mon contrat client.",
        "Pouvez-vous annuler mon abonnement avant le prochain prélèvement du {jour} {mois} ?",
    ],
    "support_technique": [
        "{appareil} plante à chaque fois que j'essaie de me connecter.",
        "Je n'arrive pas à finaliser ma commande, la page de paiement affiche une erreur 500.",
        "Le bouton « Valider le panier » ne fonctionne pas sur {appareil}.",
        "Depuis la mise à jour, {appareil} ne se lance plus du tout.",
        "Mon {produit} connecté ne se synchronise plus avec {appareil}.",
        "Je ne reçois pas le code de vérification par SMS pour me connecter.",
        "La page de mon espace client reste blanche, que ce soit sur Chrome ou Firefox.",
        "Impossible de télécharger mes factures, le lien renvoie une erreur.",
        "{appareil} me déconnecte toutes les deux minutes.",
        "Le paiement par carte est refusé sur {appareil} alors que ma carte fonctionne ailleurs.",
        "Les notifications de {appareil} ne fonctionnent plus depuis hier.",
    ],
    "modification_compte": [
        "Je souhaite changer l'adresse e-mail associée à mon compte.",
        "Pouvez-vous mettre à jour mon numéro de téléphone ? Le nouveau est le 06 {tel}.",
        "J'ai déménagé à {ville}, merci de modifier mon adresse postale sur mon compte.",
        "Comment modifier mon mot de passe ? Je pense qu'il a été compromis.",
        "Je voudrais changer le RIB utilisé pour les prélèvements de mon {abonnement}.",
        "Mon nom est mal orthographié sur mon compte, pouvez-vous le corriger ?",
        "Je me suis marié(e) et souhaite mettre à jour mon nom de famille.",
        "Merci de remplacer l'adresse de facturation de mon compte par mon adresse à {ville}.",
        "Est-il possible de fusionner mes deux comptes clients ?",
        "Je veux ajouter un second utilisateur à mon {abonnement} Famille.",
        "Comment changer la carte bancaire enregistrée dans mon profil ?",
    ],
}

# (template, label = main intent). Each e-mail mixes two intents on purpose.
AMBIGUOUS: list[tuple[str, str]] = [
    (
        "J'ai reçu une relance pour la facture {facture} alors que je l'ai déjà payée, il y a une erreur.",
        "facturation_erreur",
    ),
    (
        "Votre relance mentionne {montant} € mais ma facture était de {montant2} €. Je paierai le bon montant.",
        "facturation_relance",
    ),
    (
        "Mon colis n'est toujours pas arrivé après {jours} jours, je veux être remboursé.",
        "remboursement",
    ),
    (
        "Le colis {commande} a {jours} jours de retard ; si rien ne bouge je demanderai un remboursement.",
        "livraison_retard",
    ),
    (
        "Où en est ma commande {commande} ? Je n'ai pas d'informations sur sa livraison.",
        "livraison",
    ),
    ("Mon colis n'est pas encore là, pouvez-vous me donner le numéro de suivi ?", "livraison"),
    (
        "Je n'ai toujours pas reçu mon {produit}, pouvez-vous vérifier où il en est ?",
        "livraison_retard",
    ),
    (
        "Je n'arrive pas à modifier mon adresse e-mail, le site affiche une erreur.",
        "support_technique",
    ),
    (
        "Pouvez-vous changer mon mot de passe ? Le lien de réinitialisation ne fonctionne pas.",
        "modification_compte",
    ),
    (
        "Suite à cette nouvelle erreur de facturation, je souhaite résilier mon {abonnement}.",
        "resiliation",
    ),
    (
        "Vous m'avez facturé {montant} € de trop, merci de me rembourser la différence.",
        "facturation_erreur",
    ),
    ("Je veux résilier et être remboursé du dernier mois de mon {abonnement}.", "resiliation"),
    (
        "Remboursez-moi le mois de {mois} : l'application n'a pas fonctionné de tout le mois.",
        "remboursement",
    ),
    (
        "L'application ne me permet pas de résilier mon {abonnement}, le bouton ne répond pas.",
        "support_technique",
    ),
    (
        "Le livreur dit être passé mais je n'ai rien reçu, et le suivi indique « livré ». ",
        "livraison",
    ),
    (
        "J'ai changé d'adresse : ma commande {commande} en retard va-t-elle arriver à l'ancienne ?",
        "livraison",
    ),
    (
        "Mon paiement a été refusé sur le site et maintenant je reçois une relance pour la facture {facture}.",
        "facturation_relance",
    ),
    (
        "Je paie {montant} € par mois au lieu de {montant2} € depuis le changement de RIB, corrigez ma facture.",
        "facturation_erreur",
    ),
]

AMBIGUOUS_SHARE = 0.18
CLASS_WEIGHTS = {  # mild, realistic imbalance
    "facturation_erreur": 1.2,
    "facturation_relance": 0.9,
    "livraison": 1.0,
    "livraison_retard": 1.3,
    "remboursement": 1.2,
    "resiliation": 0.8,
    "support_technique": 1.0,
    "modification_compte": 0.7,
}


@dataclass(frozen=True)
class Email:
    """One generated e-mail."""

    id: str
    text: str
    label: str


def _fill(template: str, rng: random.Random) -> str:
    montant = rng.choice([19.99, 29.9, 35, 42.5, 59, 79.99, 120, 149, 249.9])
    return template.format(
        montant=f"{montant:g}".replace(".", ","),
        montant2=f"{round(montant * rng.choice([0.5, 0.8, 1.5, 2]), 2):g}".replace(".", ","),
        commande=f"CMD-{rng.randint(100000, 999999)}",
        facture=f"F{rng.randint(2024, 2026)}-{rng.randint(1000, 9999)}",
        produit=rng.choice(PRODUCTS),
        abonnement=rng.choice(SUBSCRIPTIONS),
        mois=rng.choice(MONTHS),
        jour=rng.randint(1, 28),
        jours=rng.choice([5, 8, 10, 12, 15, 21]),
        ville=rng.choice(CITIES),
        transporteur=rng.choice(CARRIERS),
        appareil=rng.choice(DEVICES),
        tel=" ".join(f"{rng.randint(0, 99):02d}" for _ in range(4)),
    )


def _compose(body: str, rng: random.Random) -> str:
    body = body[0].upper() + body[1:]
    greeting = rng.choice(GREETINGS)
    closing = rng.choice(CLOSINGS)
    signature = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    if rng.random() < 0.15:
        signature = signature.split(maxsplit=1)[0]
    parts = [greeting, body]
    if rng.random() < 0.3:
        parts.append(
            rng.choice(
                [
                    "Je suis client depuis plusieurs années.",
                    "C'est la première fois que cela m'arrive.",
                    "J'ai déjà appelé le service client sans succès.",
                    "Merci de traiter ma demande rapidement.",
                    "Je reste disponible par téléphone si besoin.",
                ]
            )
        )
    parts += [closing, signature]
    text = "\n".join(p for p in parts if p)
    if rng.random() < 0.08:  # a few sloppy, lowercase e-mails
        text = text.lower()
    return text


def generate(n: int, seed: int) -> list[Email]:
    """Generate ``n`` e-mails deterministically from ``seed``."""
    rng = random.Random(seed)
    n_ambiguous = round(n * AMBIGUOUS_SHARE)
    labels = list(TEMPLATES)
    weights = [CLASS_WEIGHTS[label] for label in labels]
    rows: list[tuple[str, str]] = []
    for _ in range(n - n_ambiguous):
        label = rng.choices(labels, weights=weights)[0]
        rows.append((_compose(_fill(rng.choice(TEMPLATES[label]), rng), rng), label))
    for _ in range(n_ambiguous):
        template, label = rng.choice(AMBIGUOUS)
        rows.append((_compose(_fill(template, rng), rng), label))
    rng.shuffle(rows)
    return [
        Email(id=f"email-{i:04d}", text=text, label=label) for i, (text, label) in enumerate(rows)
    ]


def write_csv(emails: list[Email], path: Path) -> None:
    """Write ``id,text,label`` rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "text", "label"])
        writer.writerows((e.id, e.text, e.label) for e in emails)


def stratified_sample(emails: list[Email], per_class: int) -> list[Email]:
    """First ``per_class`` e-mails of each label (deterministic)."""
    counts: dict[str, int] = {}
    sample = []
    for email in emails:
        if counts.get(email.label, 0) < per_class:
            sample.append(email)
            counts[email.label] = counts.get(email.label, 0) + 1
    return sample


def write_labels(path: Path) -> None:
    """Write the label definitions in the format of ``LabelSet.from_json``."""
    data = {
        "task_description": TASK_DESCRIPTION,
        "labels": [
            {"slug": slug, "display_name": display, "description": description}
            for slug, (display, description) in LABELS.items()
        ],
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=400, help="number of e-mails")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--sample-per-class", type=int, default=5)
    args = parser.parse_args()

    emails = generate(args.n, args.seed)
    write_csv(emails, args.out_dir / "emails.csv")
    write_csv(stratified_sample(emails, args.sample_per_class), args.out_dir / "emails_sample.csv")
    write_labels(args.out_dir / "emails_labels.json")

    counts: dict[str, int] = {}
    for email in emails:
        counts[email.label] = counts.get(email.label, 0) + 1
    print(f"Wrote {len(emails)} e-mails to {args.out_dir / 'emails.csv'}")
    for label, count in sorted(counts.items()):
        print(f"  {label:<22} {count}")


if __name__ == "__main__":
    main()
