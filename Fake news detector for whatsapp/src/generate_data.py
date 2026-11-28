"""Synthetic South African 'real vs fake' message dataset: WhatsApp-forward scams, rumours and normal reporting."""
import random
import pandas as pd

random.seed(11)
MONTHS = ["January", "March", "May", "July", "September", "November"]
CITIES = ["Pretoria", "Polokwane", "Mbombela", "Gqeberha", "Bloemfontein", "Pietermaritzburg", "Kimberley"]
PROVS = ["Gauteng", "Limpopo", "KwaZulu-Natal", "the Eastern Cape", "the Western Cape", "Mpumalanga", "the Free State"]
SUBURBS = ["Hatfield", "Soshanguve", "Mamelodi", "Centurion", "Sunnyside", "Atteridgeville", "Menlyn"]
NETS = ["a major network", "your mobile provider", "a leading network"]

FAKE_LOUD = [
    "URGENT!!! SASSA is paying a once-off R{amt} to EVERYONE this {m}. Click the link and share with 10 groups to qualify {link}",
    "WARNING: do NOT drink water from {c} taps tonight, authorities confirmed poisoning. Forward to everyone you love!!!",
    "Your bank account will be BLOCKED in 24 hours. Send your PIN and OTP to this number to confirm {link}",
    "FREE DATA!!! {n} is giving 50GB to anyone who shares this message with 5 friends {link}",
    "SHOCKING: government is HIDING that load shedding will last for years, they do not want you to know. Share before it is deleted!",
    "BREAKING!!! Taxi associations will shut down the whole country on Monday. Stay home. Forward to all groups!!!",
    "Banknotes with this serial number are being withdrawn, check your wallet NOW and share with family {link}",
    "Doctors do not want you to know this tea cures high blood pressure in 3 days. Share if you care about your family!!!",
    "Congratulations!!! You won R{amt} in the national lottery draw, reply with your ID number to claim {link}",
    "ALERT: schools in {p} closed tomorrow because of a deadly virus, confirmed by a nurse friend. Pass it on!!!",
]
FAKE_CALM = [
    "A source close to the department says income tax will double next month, though no official statement has been made.",
    "Sources say the repo rate will be cut by a full three percent next week, the Reserve Bank has not responded to questions.",
    "It is reported that all grant payments in {p} will be paused after {m}, according to a message circulating in community groups.",
    "A voice note from someone who works at the municipality claims {c} will have no water for two weeks starting tomorrow.",
    "Insiders reveal that electricity will be free for all households from {m}, an announcement is expected soon.",
    "Parents are being told a new compulsory school fee of R{amt} will start in {p}, but nobody can say who announced it.",
]
REAL_CALM = [
    "The South African Reserve Bank's Monetary Policy Committee kept the repo rate unchanged, citing inflation expectations and exchange rate risks.",
    "Eskom said load shedding will be suspended from 22:00 after additional generation capacity returned to the grid.",
    "Statistics South Africa released its quarterly labour force survey, showing a small change in the unemployment rate.",
    "The City of Tshwane announced planned water maintenance in {s} from 08:00 to 16:00; residents are advised to store water.",
    "The South African Weather Service issued a yellow level 4 warning for disruptive rain in parts of {p}.",
    "SASSA confirmed that grant payment dates for {m} are available on its official website and through its toll-free line.",
    "National Treasury tabled the budget review in Parliament, and the department said the full documents are available online.",
    "The Department of Basic Education published the examination timetable, and schools were reminded to confirm venues with districts.",
    "Metrorail said services between {c} and the city would resume after repairs, with delays expected during peak hours.",
    "The Gautrain Management Agency announced a revised timetable for the long weekend, effective from Friday.",
]
REAL_URGENT = [
    "URGENT: Eskom confirms stage 4 load shedding from 16:00 today, residents are asked to charge devices early.",
    "ALERT: the weather service warns of flooding in {p} tonight, motorists are urged to avoid low-lying bridges.",
    "BREAKING: the Reserve Bank announces its next interest rate decision, markets reacted within minutes of the statement.",
    "WARNING from the City: water supply in {s} will be interrupted tonight, tankers will be stationed at the local clinic.",
]
PREFIX = ["", "", "", "Please read: ", "Just in: ", "Someone sent me this: ", "Heard on the radio: ", "Not sure if true but ", "Group admin says: ", "Saw this on my timeline: "]
SUFFIX = ["", "", " Posted at {h}:{mm}.", " Seen in a community group.", " Shared by a colleague.", " Message received on {d} {m2}.", " Forwarded many times."]


def fill(t):
    return t.format(amt=random.choice([350, 700, 1500, 3500, 5000, 20000]), m=random.choice(MONTHS), c=random.choice(CITIES),
                    p=random.choice(PROVS), s=random.choice(SUBURBS), n=random.choice(NETS),
                    link=random.choice(["bit.ly/xk3j9", "tinyurl.com/free-grant", "wa.me/claim-now", "https://sassa-grant.claim-now.site"]))


def decorate(text):
    suf = random.choice(SUFFIX).format(h=random.randint(5, 22), mm=random.choice(["00", "15", "30", "45", "05", "50"]),
                                       d=random.randint(1, 28), m2=random.choice(MONTHS))
    return random.choice(PREFIX) + text + suf


def build(n=6000, noise=0.03):
    rows = []
    for _ in range(n):
        fake = random.random() < 0.45
        pool = (FAKE_LOUD if random.random() < 0.72 else FAKE_CALM) if fake else (REAL_CALM if random.random() < 0.88 else REAL_URGENT)
        text = decorate(fill(random.choice(pool)))
        if fake and random.random() < 0.25: text = text.lower()
        label = "fake" if fake else "real"
        if random.random() < noise: label = "real" if label == "fake" else "fake"   # labelling mistakes
        rows.append((text, label))
    return pd.DataFrame(rows, columns=["text", "label"]).drop_duplicates().reset_index(drop=True)


if __name__ == "__main__":
    df = build(); df.to_csv("data/sa_news.csv", index=False)
    print(len(df), df.label.value_counts().to_dict())
