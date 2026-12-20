"""Build a deterministic SMS synthetic dataset and assign safe augmentations per fold."""
from __future__ import annotations

import sys as _s, pathlib as _p; _s.path[:0] = [str(_d) for _d in _p.Path(__file__).resolve().parent.parent.iterdir() if _d.is_dir() and not _d.name.startswith('_')]
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

import pandas as pd

from prepare_training import ROOT, SEED, template

PROCEDURE="scenario_grammar_v2+lexical_paraphrase_v1"

# Scenario patterns composed independently of the source messages.
HAM={
    "plans":(
        "Free for {event} {time}? I can meet you near the {place}.",
        "Shall we move {event} to {time}? I've got to be at the {place} first.",
        "We can still go to {event}. Text me when you leave the {place}.",
        "{event_title} is going ahead. Meet outside the {place} {time}.",
        "I can make {event} after all. Want me to pick you up?",
        "Are we doing {event} at the {place} or somewhere else this time?",
        "Turns out {event} was moved to {time}. Can you let the others know?",
        "I'll be near the {place} {time}. Fancy joining me for {event}?",
        "Think I'll have to miss {event}. Let me know how it went.",
        "{event_title} finished earlier than expected. Want to meet at the {place}?",
        "I'll go straight from work to {event}. Could you take my {item} with you?",
        "Did we say {time} for {event}? My calendar has two different times.",
    ),
    "errands":(
        "Picked up the {item} on my way home. It's in the hall cupboard.",
        "Leave the {item} by the {place} if I don't get there before you.",
        "Any chance you could bring the {item} round {time}? I forgot to pack mine.",
        "I can stop at the {place} for the {item}. Is there anything else we need?",
        "Found your {item} tucked behind the seat. I'll bring it {time}.",
        "The {item} is ready to collect from the {place}. Shall I get it for you?",
        "Don't carry the {item} all the way to the {place}. I can bring it in the car.",
        "Our spare {item} is in the box marked kitchen. Take it if you need it.",
        "I think I left my {item} at the {place}. Could you check when you get there?",
        "Can I borrow your {item} for {event}? I'll drop it back {time}.",
        "I've packed the {item} in the boot. Leave the other one at home.",
        "The {item} I picked up at the {place} is the wrong size. I'll take it back {time}.",
    ),
    "travel":(
        "Just passed the {place}. Won't be long unless the road gets worse.",
        "The bus is running late. Wait inside the {place} so you don't get cold.",
        "I'm by the side door of the {place}. The front entrance is shut.",
        "Taking the earlier train {time}. Should be back in time for {event}.",
        "I'll give you a lift to the {place}. Can you be ready {time}?",
        "The road by the {place} is closed today. I'll meet you on the other side.",
        "Made it to the {place}. Did your connection work out?",
        "I've got my {item} back, so I can head to the {place} now.",
        "I'm still on the bus. Can you tell them I might be late for {event}?",
        "Didn't see you at the {place}. Did you go to the other entrance?",
    ),
    "friends":(
        "Thanks again for helping with {event}. I couldn't have done it on my own.",
        "Sorry I missed your call during {event}. Is {time} a good time to ring back?",
        "Hope {event} went well. We should get together and catch up soon.",
        "I showed Dad the {item} you fixed. He says to tell you thanks.",
        "Can you check whether my {item} still works? It was fine before {event}.",
        "Just finished {event}. Wish you'd been there for the last part.",
        "No rush to answer. I just wanted to check you're feeling better after {event}.",
        "Spent the morning looking for the {item}. Guess where it turned up.",
        "I'd almost forgotten about {event}. Thanks for putting it in the calendar.",
        "You were right about the {place}. It's much easier to get there by bus.",
    ),
    "routine":(
        "Reminder for your booked slot at the {place} {time}. Please use the side entrance.",
        "Your lost {item} is at the {place}. Ask a member of staff about it.",
        "The group has moved {event} to {time}. The location stays the same.",
        "Update from the {place}: the session for {event} will take place in the small room.",
        "Your place for {event} is confirmed. Meet the organiser {time}.",
        "Collection update: your {item} has arrived. We'll hold it behind the desk until Friday.",
        "The opening time has changed. Check with the staff at the {place} before leaving.",
        "Your requested change to {event} has been recorded. The new date is in the calendar.",
    ),
}

SPAM={
    "promo":(
        "Weekend sale at {shop}: up to {discount} off {offer}. Reply CATALOGUE for the list.",
        "Stock clearance: {item_offer} and more at {shop}. Show this text in store for a discount.",
        "FLASH OFFER from {shop}. Order {offer} before {deadline} and save {discount}.",
        "New season at {shop}! Browse {offer} at introductory prices until {deadline}.",
        "Want a better price on {offer}? Visit {shop} before the sale ends {deadline}.",
        "Bundle deal on {offer} from {shop}. Text DEAL to browse the latest catalogue.",
        "Try one of our {offer} bundles at {shop}. Discount ends {deadline}.",
        "Double points on {offer} throughout the weekend at {shop}. Show this SMS at checkout.",
        "Last chance to save {discount} on {offer}. Ask in store at {shop} for the offer.",
        "Opening week at {shop}: browse {offer} or ask for an introductory quote.",
        "{shop} has reduced prices on {offer}. View offers at https://shop.example.org.",
        "Get selected {offer} for less at {shop}. Offer ends {deadline}, while stocks last.",
        "Join the {shop} sale preview for {offer}. Browse the preview at https://sale.example.org.",
        "Order {offer} from {shop} at sale prices. Show this message for free delivery.",
        "Come to {shop} for a demo of {offer}. Opening-day buyers save {discount}.",
        "Save on {offer} from {shop}. Text QUOTE for a list of our promotional prices.",
    ),
    "premium":(
        "{shop} puzzle club: a new puzzle {frequency} for {tariff}. Text PUZZLE to subscribe.",
        "Get a ringtone picked by {shop} {frequency}. Reply TONE to join. Costs {tariff}.",
        "{shop} recipe SMS: get a new menu {frequency}. Subscribe by texting MENU. {tariff}.",
        "Text QUIZ to get a new trivia question from {shop} {frequency}. Texts cost {tariff}.",
        "Paid text series from {shop}: tips about {offer} {frequency}. Join by texting TIP. {tariff}.",
        "Take the {shop} language challenge. New text {frequency} at {tariff}. Reply WORD.",
        "Subscribe for {shop} craft ideas {frequency}. It's {tariff}. Reply CRAFT to join.",
    ),
    "prize":(
        "{shop} prize draw: enter for a chance at a voucher for {offer}. Entry closes {deadline}.",
        "Enter the {shop} giveaway {deadline}. One winner gets {item_offer}. Reply DRAW for rules.",
        "Want to win {item_offer}? Join our {shop} giveaway by {deadline}.",
        "Invitation from {shop}: enter the free draw for {item_offer} at our next open day.",
        "Win a voucher for {offer} in the {shop} draw. Reply RULES to see how to enter.",
        "New contest at {shop}: tell us why you'd like {item_offer} for a chance to win.",
    ),
}

PROPS={
    "event":("dinner","band practice","the match","lunch","the workshop","your lesson","the group call",
             "the club meeting","the appointment","the film","rehearsal","the class","football practice",
             "the birthday meal","the quiz","the picnic","the school fair","the book club","the rehearsal dinner","the driving lesson",
             "the charity run","the exhibition","the swimming class","the parent meeting","the craft fair",
             "the chess match","the open rehearsal","the pottery class"),
    "time":("this morning","tomorrow","after work","this evening","around noon","before lunch",
            "next Tuesday","late Saturday","after six","first thing Monday","before the rush","tonight",
            "on the way back","after the school run","at half past five","a little before eight"),
    "place":("station","front desk","sports hall","library","bus stop","corner shop","studio","clinic",
             "gym","cafe","workshop","community hall","market","park gate","hotel entrance","ticket office",
             "bike shed","school office","visitor centre","leisure centre","laundry room","campsite"),
    "item":("bike lock","blue folder","thermos","train pass","spare key","camera","charger","notebook",
            "green scarf","folding chair","tool bag","umbrella","game controller","tent peg","power cable",
            "lunch box","wool hat","door fob","bottle opener","travel mug","earbuds","suit jacket"),
    "offer":("garden tools","tea sets","bike lights","meal kits","language classes","desk lamps",
             "camping gear","bread baskets","pet supplies","coffee beans","photo prints","winter gloves",
             "yoga mats","puzzle books","shoe racks","train fares","garden chairs","bread makers",
             "cookery lessons","craft kits","art prints","board games","travel mugs","cycle repairs",
             "tennis rackets","school bags","walking boots","reading glasses","bike helmets","haircuts",
             "laptop sleeves","plant pots","garden compost","window blinds","concert tickets"),
    "shop":("Cedar Market","Harbour Cart","Juniper Lane","Rookery Outlet","Linden Street",
            "Foxglove Store","Green Mill","Willow Square","Birch Corner","Copper Yard",
            "Nightjar Market","Stonebrook","Orchard Hall","Ashfield Depot","Pine Loft",
            "Maple Junction","Elm Wharf","Heron Yard","Lavender Gate","Sparrow Lane"),
    "item_offer":("a travel mug","a pair of bike lights","a lamp","a puzzle set","a bag of coffee",
                  "a pair of gloves","a folding chair","a tool kit","a tent","a cookbook","a tote bag"),
    "deadline":("Friday","Saturday night","the end of the month","Monday morning","Sunday evening",
                "the bank holiday","the summer fair","closing time","the next market day"),
    "discount":("10%","15%","20%","25%","30%","35%","40%"),
    "frequency":("each day","every Friday","once a week","twice a week","every evening"),
    "tariff":("30p per text","50p per message","80p per week","£1 per month","60p per week"),
}

PARAPHRASES=(
    ("please",("pls","if you can,")),("thanks",("thank you",)),
    ("tonight",("this evening",)),("this evening",("tonight",)),("right away",("straight away","immediately")),
    ("because",("as","since")),("right now",("at the moment",)),("at the moment",("right now",)),
    ("as soon as possible",("at the earliest opportunity",)),("let me know",("tell me",)),("give me a call",("ring me",)),
    ("give me a ring",("call me",)),("can't",("cannot","can not")),("cannot",("can't",)),
    ("don't",("do not",)),("do not",("don't",)),("isn't",("is not",)),("is not",("isn't",)),
    ("i'm",("I am",)),("i am",("I'm",)),("i'll",("I will",)),("i will",("I'll",)),
    ("we're",("we are",)),("we are",("we're",)),("you're",("you are",)),("you are",("you're",)),
    ("that's",("that is",)),("that is",("that's",)),("okay",("OK","all right")),("ok",("okay",)),
    ("would you like to",("do you want to",)),("need to",("have to",)),("would like to",("want to",)),
    ("at the weekend",("over the weekend",)),("back at home",("back home",)),("a bit",("a little",)),
    ("before",("prior to",)),("afterwards",("after that",)),("until",("till",)),
    ("free of charge",("at no cost",)),("free trial",("no-cost trial",)),("enter to win",("enter for a chance to win",)),
    ("special offer",("promotional deal",)),("reply to",("respond to",)),
    ("claim your",("collect your",)),("guaranteed",("assured",)),("you have won",("you've won",)),
    ("more information",("further information","more details")),("call to",("ring to",)),("selected",("chosen",)),
    ("msg",("message",)),("msgs",("messages",)),("mobile phone",("mobile",)),
    ("text us",("send us a text",)),("send a text",("text",)),("info",("information",)),
    ("for more information",("for more details",)),("thank you",("thanks",)),
    ("you'll",("you will",)),("he's",("he is",)),("she's",("she is",)),("we'll",("we will",)),
    ("you will",("you'll",)),("we will",("we'll",)),("couldn't",("could not",)),("didn't",("did not",)),
    ("won't",("will not",)),("doesn't",("does not",)),("it's",("it is",)),("that's",("that is",)),
    ("currently",("at present",)),("limited time",("short time",)),("can you",("could you",)),
    ("this offer",("this deal",)),("save on",("pay less for",)),("special price",("promotional price",)),
    ("show this message",("show this SMS",)),("show this text",("show this SMS",)),
    ("make sure",("be sure",)),("asap",("as soon as possible",)),
    ("every day",("each day",)),("each week",("every week",)),("your chance",("your opportunity",)),
    ("receive",("get",)),("sent you",("did send you",)),
    ("don't forget",("remember",)),("take care",("look after yourself",)),
)
CONTACTS=re.compile(r"https?://\S+|\bwww\.\S+|[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?<!\w)\+?\d[\d ()-]{6,}\d|\b[\w.-]+\.(?:com|net|org|io|biz|co\.uk)\b",re.I)
SENSITIVE_REQUEST=re.compile(r"\b(?:password|passcode|credit card|bank account|pin number|verification code|urgent.{0,30}verify)\b",re.I)
CONTACT_CONTEXT=re.compile(r"\b(?:call|text|txt|sms|dial|ring|reply|send|quote|code|stop|to)(?:\s+us|\s+to|\s+on)?\s+(\d{4,6})\b",re.I)

def new_messages(n, spam_share, used):
    rng=random.Random(SEED)
    counts={"spam":round(n*spam_share)}
    counts["ham"]=n-counts["spam"]
    generated=[]
    for label, library in (("ham",HAM),("spam",SPAM)):
        options=[(group,phrase) for group,phrases in library.items() for phrase in phrases]
        for j in range(counts[label]*60):
            group, phrase=options[j%len(options)]
            # Draw properties in stable order so hash seeds do not affect the output.
            args={name:rng.choice(PROPS[name]) for name in sorted(set(re.findall(r"{(\w+)}",phrase))-{"event_title"})}
            if "{event_title}" in phrase:
                args["event_title"]=rng.choice(PROPS["event"]).capitalize()
            text=phrase.format(**args)
            key=template(text)
            if key in used or len(text)>160:
                continue
            used.add(key)
            generated.append(dict(id=f"synthetic_sms_gen_{len(generated)+1:05d}",text=text,label=label,
                                  method="generation",source_group=f"sms_{label}_{group}",parent_id="",operation=group))
            counts[label]-=1
            if counts[label]==0:
                break
        if counts[label]:
            raise ValueError(f"{label}: недостаточно уникальных новых сообщений")
    return generated

def paraphrase(text, rng):
    text=CONTACTS.sub("[contact omitted]",text)
    text=CONTACT_CONTEXT.sub(lambda m:m.group(0)[:m.start(1)-m.start()]+"[short code]",text)
    if SENSITIVE_REQUEST.search(text) or not re.fullmatch(r"[\w\s.,;:!?@'\"£$%&+/\[\]()\-–—’]+",text) or len(text)<15:
        return []
    options=[]
    for original, choices in PARAPHRASES:
        match=re.search(r"(?<!\w)"+re.escape(original)+r"(?!\w)",text,re.I)
        if match:
            for replacement in choices:
                if replacement.lower()==match.group().lower():
                    continue
                replacement=replacement[0].upper()+replacement[1:] if match.start()==0 and match.group()[0].isupper() else replacement
                candidate=text[:match.start()]+replacement+text[match.end():]
                if 15<=len(candidate)<=220 and template(candidate)!=template(text):
                    options.append((candidate,f"lexical:{original}"))
    rng.shuffle(options)
    return options

def augment(train, n, spam_share, used, fold):
    rng=random.Random(SEED+fold)
    counts={"spam":round(n*spam_share)}
    counts["ham"]=n-counts["spam"]
    accepted=[]
    for label in ("ham","spam"):
        examples = list(train.loc[train.label.eq(label)].itertuples(index=False))
        rng.shuffle(examples)
        options = [(row, iter(paraphrase(row.text, rng))) for row in examples]
        # Prefer one variant per parent and give each at most one more.
        for _ in range(2):
            for row, variants in options:
                if counts[label] <= 0:
                    break
                for text, operation in variants:
                    key=template(text)
                    if not key or key in used:
                        continue
                    used.add(key)
                    accepted.append(dict(id=f"synthetic_sms_aug_{hashlib.sha256(key.encode()).hexdigest()[:20]}",
                                         text=text,label=label,method="augmentation",source_group=row.group,
                                         parent_id=row.id,operation=operation))
                    counts[label]-=1
                    break
            if counts[label] <= 0:
                break
    return accepted

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    base=args.prepared
    src=pd.read_csv(base/"sms_original.csv",dtype={"id":str})
    folds=pd.read_csv(base/"sms_folds.csv",dtype={"id":str})
    enrichment=pd.read_csv(base/"sms_verified_pool.csv")
    real=set(src.text.map(template)) | set(enrichment.text.map(template))
    manifest=ROOT/"data/interim/sms_enrichment/sms_enrichment_manifest.csv"
    real.update(pd.read_csv(manifest).text.map(template))
    aug_target=len(src)//4
    spam_share=float(src.label.eq("spam").mean())
    # Keeping a reserve makes the augmentation cap safe if a fold lacks eligible parents.
    generated=new_messages(len(src)-aug_target+350,spam_share,real.copy())
    materialized=[]
    stats=[]
    for fold, split in folds.groupby("fold",sort=True):
        train=src.merge(split.loc[split.role.eq("train"),["id","small_train"]],on="id",validate="one_to_one")
        used=real | {template(row["text"]) for row in generated}
        aug=augment(train,aug_target,spam_share,used,int(fold))
        # Keep the allocation across labels when only part of the backup pool is required.
        needed=len(src)-len(aug)
        spam_n=int(src.label.eq("spam").sum())-sum(r["label"]=="spam" for r in aug)
        chosen=([row for row in generated if row["label"]=="ham"][:needed-spam_n] +
                [row for row in generated if row["label"]=="spam"][:spam_n])
        rows=chosen+aug
        assert len(rows)==len(src) and len(aug)<=aug_target
        assert len({template(row["text"]) for row in rows})==len(rows)
        random.Random(SEED+int(fold)).shuffle(rows)
        materialized.extend(dict(row,fold=int(fold),accepted=1,generator=PROCEDURE,seed=SEED+int(fold)) for row in rows)
        small_ids=set(train.loc[train.small_train.eq(1),"id"])
        stats.append(dict(fold=int(fold),total=len(rows),generation=len(chosen),augmentation=len(aug),
                          label_counts=dict(Counter(row["label"] for row in rows)),
                          augmentation_in_small_train=sum(r["parent_id"] in small_ids for r in aug)))
    args.out.mkdir(parents=True,exist_ok=True)
    p=args.out/"sms_synthetic.csv"
    pd.DataFrame(materialized).to_csv(p,index=False,encoding="utf-8")
    summary=dict(generator=PROCEDURE,original_examples=len(src),expected_per_fold=len(src),
                 augmentation_limit=0.25,unique_texts=len({r["text"] for r in materialized}),
                 distinct_new_texts=len({r["text"] for r in materialized if r["method"]=="generation"}),
                 validation="deterministic_format_exact_normalized_dedup_fold_parent_and_contact_filters",
                 scenario_patterns=sum(len(v) for library in (HAM,SPAM) for v in library.values()),
                 independent_manual_review="not_performed",folds=stats)
    (args.out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False))

if __name__=="__main__":
    main()
