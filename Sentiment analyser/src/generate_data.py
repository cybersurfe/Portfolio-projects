"""Builds a synthetic South African social-media sentiment dataset (code-switching + local slang)."""
import random
import pandas as pd

random.seed(42)

TOPICS = {
    "load shedding": {
        "pos": ["Power came back an hour before the schedule said it would", "Solar setup is paying off, we did not even notice stage 4 last night", "No load shedding today and I can finally cook in peace"],
        "neg": ["Stage 6 again and the fridge is warm", "Third outage this week and my work call just dropped", "Load shedding schedule changed again, nobody can plan anything"],
        "neu": ["Stage 2 load shedding from 18:00 to 22:00 tonight", "Municipality published the new load shedding schedule", "Checking the load shedding app before I leave for work"]},
    "gautrain": {
        "pos": ["The Gautrain was on time and clean, Pretoria to Sandton in no time", "Skipped the N1 traffic thanks to the Gautrain this morning", "Gautrain from Hatfield is the best part of my commute"],
        "neg": ["Gautrain delayed again and I missed my interview", "Parking at the station was full at 6am, so annoying", "Gautrain fares keep going up for the same service"],
        "neu": ["Taking the Gautrain from Hatfield to Rosebank today", "Gautrain timetable changes start on Monday", "Bus feeder route stops outside the Menlyn station"]},
    "minibus taxi": {
        "pos": ["Taxi driver was friendly and the ride was smooth to Soweto", "Got a seat in the taxi at the rank, what a win", "The taxi marshal helped me find the right route"],
        "neg": ["Taxi was overloaded and the driver ignored every red light", "Waited two hours at the rank for a taxi to Mamelodi", "Taxi fare went up again with no warning"],
        "neu": ["Taxi to Bree rank leaves from the corner", "Taxi fare from Mabopane to town is quoted per person", "Rank is busy this morning because of the long weekend"]},
    "data costs": {
        "pos": ["Got a decent data bundle for a fair price and the speed is great", "Fibre finally reached our street and streaming works", "Night data deal saved my month"],
        "neg": ["Data finished in two days, the prices are painful", "Network keeps dropping and I still paid for the full bundle", "Out of data again before month end"],
        "neu": ["Buying a data bundle before the lecture starts", "My phone contract renews next month", "Checking prepaid data balance on the app"]},
    "springboks": {
        "pos": ["What a performance by the Springboks tonight, the whole country is singing", "That last minute try was unreal", "The scrum was dominant and the crowd was loud"],
        "neg": ["Springboks gave away easy points and the defence was poor", "That referee decision ruined the whole match", "Terrible kicking game from our team tonight"],
        "neu": ["Springboks kick off at 21:00 on Saturday", "Team announcement comes out on Thursday", "Watching the match at a friend's braai"]},
    "fuel price": {
        "pos": ["Petrol price is dropping next month, finally some relief", "Fuel decrease announced, filling up this weekend", "Diesel price cut helps the transport sector"],
        "neg": ["Another petrol price hike and salaries stay the same", "Fuel is getting too expensive to drive to work", "Fuel levy keeps rising and everything gets pricier"],
        "neu": ["Fuel price adjustment takes effect on Wednesday", "Petrol 95 inland price was published", "Filling up at the garage before the trip to Durban"]},
    "grocery delivery": {
        "pos": ["Groceries arrived in 20 minutes and everything was fresh", "Delivery driver was polite and the app is easy to use", "Loved the app deals this week, saved a lot"],
        "neg": ["Order arrived late and half the items were missing", "Delivery fee is too high for a small basket", "App crashed at checkout and I lost my cart"],
        "neu": ["Ordering groceries for the braai on Sunday", "Delivery slot booked for 17:00", "Comparing prices between two supermarkets"]},
    "home affairs queue": {
        "pos": ["Smart ID collected in one visit and the staff were helpful", "Online booking worked and I was out in an hour", "Queue moved fast and the official was patient"],
        "neg": ["Queued since 5am and the system went offline", "Spent the whole day at the office and still no ID", "Nobody could tell us which queue to stand in"],
        "neu": ["Booking an appointment for my passport renewal", "Office opens at 08:00 on weekdays", "Bringing my certified copies for the application"]},
}
POS_I = ["lekker!", "shame, what a relief", "sharp sharp", "yebo!", "ja nee, nice", "heita", "ayoba", "love this"]
NEG_I = ["eish", "yoh", "ay no man", "hayibo", "ag man", "this is nonsense", "sies", "haibo"]
NEU_I = ["", "", "ja", "is it", "so I heard", "FYI", "now now"]
CROSS = ["eish", "shame", "yoh", "lekker", "ja nee"]  # slang that shows up in every class
GENERIC = {"pos": ["this is so good", "best thing today", "finally something works", "I am so happy right now"],
           "neg": ["this is too much", "I am so done", "worst again", "cannot take this anymore"],
           "neu": ["just saying", "noted", "update later", "sharing this"]}


def typo(text):
    words = text.split()
    cand = [i for i, w in enumerate(words) if len(w) > 4 and w.isalpha()]
    if cand:
        i = random.choice(cand); w = words[i]; k = random.randrange(len(w) - 1)
        words[i] = w[:k] + w[k + 1] + w[k] + w[k + 2:]
    return " ".join(words)


def make_row(topic, label):
    """Mix of easy posts, slang-only posts, sarcasm, short posts and typos, so the task is not trivial."""
    pool = {"pos": POS_I, "neg": NEG_I, "neu": NEU_I}[label]
    r = random.random()
    if r < 0.55:                                   # standard: topic sentence carries the sentiment
        base, inter = random.choice(TOPICS[topic][label]), random.choice(pool)
    elif r < 0.80:                                 # slang-driven: neutral facts, slang carries the feeling
        base, inter = random.choice(TOPICS[topic]["neu"]), random.choice(pool)
    elif r < 0.88 and label == "neg":              # sarcasm: "lekker, stage 6 again"
        base, inter = random.choice(TOPICS[topic]["neg"]), random.choice(POS_I)
    else:                                          # short generic post
        base, inter = random.choice(GENERIC[label]), random.choice(pool)
    if random.random() < 0.15: inter = random.choice(CROSS)   # ambiguous slang shows up everywhere
    text = f"{inter}, {base}" if random.random() < 0.5 else f"{base} {inter}"
    text = text.strip(", ")
    if random.random() < 0.4: text += " #" + topic.replace(" ", "").title()
    if random.random() < 0.2 and label != "neu": text += "!!!"
    if random.random() < 0.3: text = text.lower()
    if random.random() < 0.12: text = typo(text)
    return text


def build(n=3000, noise=0.05):
    rows = []
    for _ in range(n):
        topic = random.choice(list(TOPICS))
        label = random.choices(["pos", "neg", "neu"], weights=[0.30, 0.42, 0.28])[0]
        text = make_row(topic, label)
        if random.random() < noise:  # human labellers disagree sometimes
            label = random.choice([l for l in ["pos", "neg", "neu"] if l != label])
        rows.append((text, topic, {"pos": "positive", "neg": "negative", "neu": "neutral"}[label]))
    return pd.DataFrame(rows, columns=["text", "topic", "sentiment"])


if __name__ == "__main__":
    df = build()
    df.to_csv("data/sa_posts.csv", index=False)
    print(df.sample(6, random_state=1).to_string())
