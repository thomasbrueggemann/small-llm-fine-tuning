"""Synthetic shipping datasets for the course.

Two tasks, each one a real pattern in container shipping:

  booking   customer booking-request email  ->  structured JSON      (all missions)
  triage    customer email                  ->  one intent label     (going further)

Everything is generated from templates with a fixed random seed, so every
learner gets identical data. Companies, people and booking numbers are
fictional. Port codes (UN/LOCODE) and container codes (ISO 6346) are real.

Generating data from templates is itself a real technique: it gives perfectly
consistent labels and lets you control the mix. Its weakness is that real
emails are messier than any template, which the course discusses.
"""

from __future__ import annotations

import datetime as dt
import json
import random
import re
from pathlib import Path

from . import common as c

# --------------------------------------------------------------------------- reference data

# UN/LOCODE -> names people actually write in emails
PORTS = {
    "CNSHA": ["Shanghai", "Shanghai, China", "SHA"],
    "CNNGB": ["Ningbo", "Ningbo-Zhoushan", "Ningbo, CN"],
    "CNYTN": ["Yantian", "Yantian (Shenzhen)", "Shenzhen Yantian"],
    "CNTAO": ["Qingdao", "Qingdao, China"],
    "SGSIN": ["Singapore", "SIN"],
    "KRPUS": ["Busan", "Pusan", "Busan, Korea"],
    "VNSGN": ["Ho Chi Minh City", "HCMC", "Saigon"],
    "INNSA": ["Nhava Sheva", "JNPT", "Nhava Sheva (Mumbai)"],
    "AEJEA": ["Jebel Ali", "Jebel Ali, Dubai", "Dubai (Jebel Ali)"],
    "LKCMB": ["Colombo", "Colombo, Sri Lanka"],
    "MYPKG": ["Port Klang", "Klang"],
    "NLRTM": ["Rotterdam", "Rotterdam, NL", "RTM"],
    "DEHAM": ["Hamburg", "Hamburg, Germany", "HAM"],
    "DEBRV": ["Bremerhaven", "Bremerhaven, DE"],
    "BEANR": ["Antwerp", "Antwerpen", "Antwerp, Belgium"],
    "GBFXT": ["Felixstowe", "Felixstowe, UK"],
    "FRLEH": ["Le Havre", "Le Havre, France"],
    "ESALG": ["Algeciras", "Algeciras, Spain"],
    "ESVLC": ["Valencia", "Valencia, ES"],
    "ITGOA": ["Genoa", "Genova"],
    "GRPIR": ["Piraeus", "Piraeus, Greece"],
    "DKAAR": ["Aarhus", "Aarhus, Denmark"],
    "PLGDN": ["Gdansk", "Gdańsk", "Gdansk, Poland"],
    "USNYC": ["New York", "New York/New Jersey", "NYNJ"],
    "USLAX": ["Los Angeles", "LA", "Los Angeles, CA"],
    "USSAV": ["Savannah", "Savannah, GA"],
    "USHOU": ["Houston", "Houston, TX"],
    "BRSSZ": ["Santos", "Santos, Brazil"],
    "MXZLO": ["Manzanillo", "Manzanillo, MX"],
    "ZADUR": ["Durban", "Durban, South Africa"],
    "MAPTM": ["Tanger Med", "Tanger-Med", "Tangier Med"],
    "TRMER": ["Mersin", "Mersin, Turkey"],
}
ASIA = ["CNSHA", "CNNGB", "CNYTN", "CNTAO", "SGSIN", "KRPUS", "VNSGN", "INNSA", "AEJEA", "LKCMB", "MYPKG"]
EUROPE = ["NLRTM", "DEHAM", "DEBRV", "BEANR", "GBFXT", "FRLEH", "ESALG", "ESVLC", "ITGOA", "GRPIR", "DKAAR", "PLGDN", "MAPTM", "TRMER"]
AMERICAS_AFRICA = ["USNYC", "USLAX", "USSAV", "USHOU", "BRSSZ", "MXZLO", "ZADUR"]

# Canonical container type -> ways customers write it (incl. ISO 6346 size-type codes)
CONTAINERS = {
    "20DV": ["20' dry", "20ft", "20 foot dry container", "20GP", "22G1", "20' standard"],
    "40DV": ["40' dry", "40ft", "40 foot standard", "40GP", "42G1", "40' DC"],
    "40HC": ["40' high cube", "40HC", "40ft HC", "45G1", "40' HQ", "40 high cube"],
    "40RF": ["40' reefer", "40ft reefer", "40RH", "45R1", "40' reefer high cube", "40 RF"],
}

# canonical commodity -> (ways it's written, container types, reefer temp, dangerous goods)
COMMODITIES = {
    "furniture": (["furniture", "flat-pack furniture", "wooden furniture"], ["40HC", "40DV"], None, None),
    "auto parts": (["auto parts", "automotive spare parts", "car parts"], ["40DV", "20DV", "40HC"], None, None),
    "garments": (["garments", "textiles / garments", "apparel"], ["40HC", "40DV"], None, None),
    "electronics": (["consumer electronics", "electronics", "electronic goods"], ["40HC", "40DV"], None, None),
    "machinery": (["machinery", "industrial machinery", "machine parts"], ["20DV", "40DV"], None, None),
    "plastic granules": (["plastic granules", "PE granules", "polymer resin"], ["20DV", "40DV"], None, None),
    "coffee beans": (["green coffee beans", "coffee beans", "coffee in bags"], ["20DV"], None, None),
    "wine": (["wine", "bottled wine", "wine in cartons"], ["20DV", "40DV"], None, None),
    "frozen shrimp": (["frozen shrimp", "frozen shrimps", "shrimp, frozen"], ["40RF"], -18, None),
    "frozen chicken": (["frozen chicken", "frozen poultry", "chicken (frozen)"], ["40RF"], -18, None),
    "chilled beef": (["chilled beef", "beef, chilled", "chilled meat (beef)"], ["40RF"], -1, None),
    "bananas": (["bananas", "fresh bananas"], ["40RF"], 13, None),
    "pharmaceuticals": (["pharmaceuticals", "pharma products", "medicines"], ["40RF"], 5, None),
    "lithium-ion batteries": (["lithium-ion batteries", "Li-ion batteries", "lithium ion battery packs"], ["20DV", "40DV"], None, ("UN3480", "9")),
    "paint": (["paint", "paint in drums", "industrial paint"], ["20DV"], None, ("UN1263", "3")),
    "aerosols": (["aerosols", "aerosol cans", "spray cans"], ["20DV", "40DV"], None, ("UN1950", "2.1")),
    "sodium hydroxide": (["sodium hydroxide", "caustic soda", "caustic soda flakes"], ["20DV"], None, ("UN1823", "8")),
}

# Deliberately obviously-fictional names, so no screenshot can be mistaken for a real customer.
COMPANIES = [
    "Example Textiles GmbH", "Example Traders Ltd", "Example Auto Components", "Example Home SAS",
    "Example Seafood Co.", "Example Fresh Exports", "Example Polymers Sp. z o.o.", "Example Pharma Pvt Ltd",
    "Example Garments Group", "Example Wines S.L.", "Example Chemicals FZE", "Example Machinery Inc.",
    "Example Furniture BV", "Example Electronics Co., Ltd", "Example Citrus (Pty) Ltd", "Example Paints A.Ş.",
]
PEOPLE = ["Anna Weber", "Li Wei", "Rahul Mehta", "Sofia Martínez", "Tom Becker", "Nguyen Thi Lan", "Pierre Durand",
          "Kasia Nowak", "James O'Connor", "Fatima Al-Sayed", "Kenji Sato", "Lars Jensen", "Ana Souza", "Mehmet Yılmaz"]

TRIAGE_LABELS = [
    "booking_request", "booking_amendment", "cancellation", "tracking", "documentation",
    "rate_quote", "detention_demurrage", "rollover_complaint",
]

TASKS = {
    "booking": {
        "description": "Extract a booking request email into JSON",
        "scorer": "json_fields",
        "system": "Extract the booking request from the email as JSON with the keys origin, destination, "
                  "container_type, quantity, commodity, cargo_ready_date, reefer_temp_c, dangerous_goods. "
                  "Use UN/LOCODEs for ports. Use null for anything not stated.",
    },
    "triage": {
        "description": "Classify a customer email into one intent",
        "scorer": "exact",
        "system": "Classify the customer email. Answer with exactly one label: " + ", ".join(TRIAGE_LABELS) + ".",
        "labels": TRIAGE_LABELS,
    },
}


def _booking_no(rng) -> str:
    """Obviously fake booking numbers (TST + 6 digits) that can't collide with real ones."""
    return f"TST{rng.randrange(100_000, 999_999)}"


def _port(rng, code):
    return rng.choice(PORTS[code])


def _date_text(rng, d: dt.date) -> str:
    day = d.day
    suffix = "th" if 11 <= day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return rng.choice([
        d.strftime("%d %B %Y"), d.strftime("%d/%m/%Y"), d.isoformat(), d.strftime("%B ") + f"{day}{suffix}, {d.year}",
        f"{day}{suffix} {d.strftime('%b')} {d.year}", d.strftime("%d.%m.%Y"), d.strftime("%a %d %b %Y"),
    ])


# --------------------------------------------------------------------------- booking emails


def _booking_example(rng: random.Random) -> dict:
    lane = rng.random()
    if lane < 0.55:
        origin, dest = rng.choice(ASIA), rng.choice(EUROPE)
    elif lane < 0.75:
        origin, dest = rng.choice(EUROPE), rng.choice(AMERICAS_AFRICA)
    elif lane < 0.9:
        origin, dest = rng.choice(ASIA), rng.choice(AMERICAS_AFRICA)
    else:
        origin, dest = rng.choice(AMERICAS_AFRICA), rng.choice(EUROPE)

    commodity = rng.choice(list(COMMODITIES))
    names, ctypes, temp, dg = COMMODITIES[commodity]
    ctype = rng.choice(ctypes)
    qty = rng.choice([1, 1, 1, 2, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20])
    ready = dt.date(2027, 1, 4) + dt.timedelta(days=rng.randrange(0, 300))
    has_date = rng.random() > 0.12  # some customers forget: the right answer is then null

    label = {
        "origin": origin,
        "destination": dest,
        "container_type": ctype,
        "quantity": qty,
        "commodity": commodity,
        "cargo_ready_date": ready.isoformat() if has_date else None,
        "reefer_temp_c": temp,
        "dangerous_goods": {"un_number": dg[0], "imo_class": dg[1]} if dg else None,
    }

    o, d = _port(rng, origin), _port(rng, dest)
    cont = rng.choice(CONTAINERS[ctype])
    goods = rng.choice(names)
    date = _date_text(rng, ready) if has_date else None
    company, person = rng.choice(COMPANIES), rng.choice(PEOPLE)
    qty_txt = rng.choice([str(qty), f"{qty} x", f"{qty}x"]) if qty > 1 or rng.random() < 0.5 else rng.choice(["1", "one", "a single"])
    temp_txt = ""
    if temp is not None:
        temp_txt = rng.choice([f"Set temp {temp:+d}°C.", f"Temperature: {temp} C", f"reefer at {temp} degrees", f"carriage temp {temp}°C"])
    dg_txt = ""
    if dg:
        dg_txt = rng.choice([f"Cargo is DG: {dg[0]}, class {dg[1]}.", f"Hazardous - {dg[0]} / IMO {dg[1]}",
                             f"Please note dangerous goods, UN no. {dg[0][2:]}, IMDG class {dg[1]}."])
    ready_txt = ""
    if date:
        ready_txt = rng.choice([f"Cargo ready {date}.", f"Ready for pickup on {date}.", f"cargo ready date: {date}",
                                f"Goods will be ready by {date}.", f"CRD {date}"])
    greet = rng.choice(["Hi team,", "Dear Sir/Madam,", "Hello,", "Hi,", "Good morning,", "Dear booking team,", "Hallo zusammen,", "Hola,"])
    sign = rng.choice([f"Best regards,\n{person}\n{company}", f"Thanks,\n{person}", f"BR\n{person.split()[0]}",
                       f"Kind regards\n{person} | Logistics\n{company}", f"--\n{person}\nSent from my phone"])
    extras = rng.choice(["", "", "Please send the booking confirmation asap.", "Our ref: PO-" + str(rng.randrange(10000, 99999)) + ".",
                         "Let me know the next available vessel.", "Rate as per our contract please.", "Thanks in advance!"])

    style = rng.randrange(5)
    if style == 0:
        body = (f"{greet}\n\nWe would like to book {qty_txt} {cont} from {o} to {d} for {goods}. "
                f"{ready_txt} {temp_txt} {dg_txt} {extras}\n\n{sign}")
    elif style == 1:
        lines = [f"POL: {o}", f"POD: {d}", f"Equipment: {qty_txt} {cont}", f"Commodity: {goods}"]
        if date:
            lines.append(f"Cargo ready: {date}")
        if temp_txt:
            lines.append(temp_txt)
        if dg_txt:
            lines.append(dg_txt)
        rng.shuffle(lines)
        body = f"{greet}\n\nPlease book:\n" + "\n".join("- " + x for x in lines) + f"\n\n{extras}\n{sign}"
    elif style == 2:
        body = (f"need space {o} -> {d}, {qty_txt} {cont}, {goods}. {ready_txt.lower()} {temp_txt} {dg_txt}\n{sign}")
    elif style == 3:
        body = (f"{greet}\n\nCould you please quote and book a shipment of {goods} ({qty_txt} {cont}). "
                f"Loading in {o}, discharge {d}. {ready_txt} {dg_txt} {temp_txt}\n{extras}\n\n{sign}")
    else:
        body = (f"Subject: Booking request {o} - {d}\n\n{greet}\nWe have {goods} going to {d}. "
                f"Pick up at {o}, we need {qty_txt} {cont}. {temp_txt} {dg_txt} {ready_txt}\n\n{sign}")
    body = re.sub(r"[ ]{2,}", " ", body).replace(" \n", "\n").strip()
    return {
        "messages": [
            {"role": "system", "content": TASKS["booking"]["system"]},
            {"role": "user", "content": body},
            {"role": "assistant", "content": json.dumps(label, ensure_ascii=False)},
        ]
    }


# --------------------------------------------------------------------------- triage emails

TRIAGE_TEMPLATES = {
    "booking_request": [
        "Hi, we need {n} x {cont} from {a} to {b}, cargo ready {date}. Please book.",
        "Please reserve space for {n} {cont} {a} to {b} next week. Commodity {goods}.",
        "New booking please: POL {a}, POD {b}, {n}x{cont}, {goods}.",
    ],
    "booking_amendment": [
        "Please change booking {bk}: quantity should be {n} x {cont} instead.",
        "For booking {bk}, can you update the POD to {b}? Customer changed destination.",
        "Kindly amend {bk}, cargo ready date moved to {date}.",
    ],
    "cancellation": [
        "Please cancel booking {bk}, the order was withdrawn by our customer.",
        "We no longer need the space on {bk}. Cancel please and confirm no fees apply.",
        "Cancel {bk} - shipment postponed indefinitely.",
    ],
    "tracking": [
        "Where is container {cntr}? It should have arrived in {b} by now.",
        "Can you give me the current ETA for booking {bk}?",
        "Status update please for {cntr}, our consignee is asking.",
    ],
    "documentation": [
        "The bill of lading for {bk} has the wrong consignee address, please issue a corrected draft.",
        "Please send the BL copy and the invoice for booking {bk}.",
        "We haven't received the arrival notice for {cntr} yet. Can you resend?",
    ],
    "rate_quote": [
        "What is your rate for {n} x {cont} {a} to {b} for shipment in {month}?",
        "Please quote all-in freight {a} - {b}, {cont}, {goods}.",
        "Could you share spot rates from {a} to {b} for next month?",
    ],
    "detention_demurrage": [
        "We received a demurrage invoice for {cntr} but the delay was caused by the terminal. Please waive.",
        "How many free days do we have at {b} for booking {bk}? Want to avoid detention charges.",
        "Dispute: detention charges on {cntr} are wrong, container was returned on {date}.",
    ],
    "rollover_complaint": [
        "Our cargo on {bk} was rolled AGAIN. This is the second time, we need an explanation.",
        "Why was {bk} not loaded on the planned vessel? Our customer is furious about the rollover.",
        "We were informed {bk} is rolled to next week. Unacceptable, we had a confirmed booking.",
    ],
}


def _triage_example(rng: random.Random) -> dict:
    label = rng.choice(TRIAGE_LABELS)
    a, b = rng.choice(ASIA + AMERICAS_AFRICA), rng.choice(EUROPE)
    slots = {
        "n": rng.choice([1, 2, 3, 5, 10]), "cont": rng.choice(["20ft", "40HC", "40' reefer", "40' dry"]),
        "a": _port(rng, a), "b": _port(rng, b), "date": _date_text(rng, dt.date(2027, 1, 4) + dt.timedelta(days=rng.randrange(300))),
        "goods": rng.choice([n[0] for n in COMMODITIES.values()]), "bk": _booking_no(rng),
        "cntr": "DEMO" + str(rng.randrange(1_000_000, 9_999_999)),  # not a valid ISO 6346 owner code, on purpose
        "month": rng.choice(["March", "April", "May", "June"]),
    }
    text = rng.choice(TRIAGE_TEMPLATES[label]).format(**slots)
    greet = rng.choice(["", "Hi team, ", "Hello, ", "Dear CS, "])
    sign = rng.choice(["", "\nThanks", "\nBR " + rng.choice(PEOPLE).split()[0], "\nRegards, " + rng.choice(COMPANIES)])
    return {
        "messages": [
            {"role": "system", "content": TASKS["triage"]["system"]},
            {"role": "user", "content": greet + text + sign},
            {"role": "assistant", "content": label},
        ]
    }


# --------------------------------------------------------------------------- writing it all

SIZES = {  # train / valid / test
    "booking": (160, 16, 60),   # 60 test emails: each one is worth ~1.7 points of score
    "triage": (160, 16, 48),
}
MAKERS = {"booking": _booking_example, "triage": _triage_example}


def make_all(out_root: Path = c.DATA_DIR) -> None:
    for task, maker in MAKERS.items():
        rng = random.Random(f"{task}-v1")
        n_train, n_valid, n_test = SIZES[task]
        rows = [maker(rng) for _ in range(n_train + n_valid + n_test)]
        out = out_root / task
        splits = {"train": rows[:n_train], "valid": rows[n_train:n_train + n_valid], "test": rows[n_train + n_valid:]}
        for name, split in splits.items():
            c.write_jsonl(out / f"{name}.jsonl", split)
        (out / "task.json").write_text(json.dumps(TASKS[task], indent=1), encoding="utf-8")
        c.console.print(f"[bold]{task:>9}[/]  {TASKS[task]['description']}: "
                        f"{n_train} train / {n_valid} valid / {n_test} test -> {out}")
    c.console.print("\nOpen data/booking/train.jsonl: every line is one email and the JSON we want back.")
