"""
Analyze restaurant reviews and extract complaints using Gemini (FREE).
"""
from __future__ import annotations

import json
import time
from collections import Counter

from src.analyzer import analyze_reviews


# ============================================================
# INPUT: A list of restaurant reviews
# ============================================================
SAMPLE_REVIEWS = [
    "Kacchi biriyani ta oshadharon chilo, meat ekdom soft!",
    "Service onek slow, 40 min wait korte hoise :(",
    "Fuchka ta darun, tok-jhal perfect balance.",
    "Waiter er bebohar valo chilo na, rude lagse.",
    "Tehari beshi jhal hoye geche, khete koshto.",
    "Environment ta khub cozy, date er jonno perfect.",
    "Chicken fry ta pura dry, kono juice nai.",
    "Ami ageo aschi, quality ekhon onek better.",
    "Shawarma ta thanda chilo, reheat kore dise mone holo.",
    "Faluda khub moja, abar try korbo!",
    "Beef rezala ekdom authentic taste, loved it.",
    "Burger e sauce kom chilo, ektu dry laglo.",
    "Place ta onek noisy, properly kotha bola jay na.",
    "Pani puri ekdom fresh, pani ta darun.",
    "Set menu price onek beshi, value for money na.",
    "Ilish maach ta fresh chilo na, ektu gondho chilo.",
    "Khichuri ta ekdom home made feel, khub valo.",
    "Staff ra helpful, but order ektu vul niye asche.",
    "Cold coffee ta beshi misti, sugar kom dile valo hoto.",
    "BBQ chicken ta pura burnt, black hoye gesilo.",
    "Naan ta gorom chilo, kintu curry thanda.",
    "Soup ta watery, kono thicknes nai.",
    "Ami khub satisfied, 10/10 dibo.",
    "Pasta ta overcokd, mushy hoye gese.",
    "Cha er cup ta porishkar chilo na, disappointed.",
    "Mutton curry ekdom fatafati, ranna darun!",
    "Rice ektu adha-sidha chilo, fully cooked na.",
    "Dessert ta average, beshi hype chilo.",
    "Customer service ekdom top-notch!",
    "Chicken grill ta juicy and perfectly cooked.",
    "Dal e lobon beshi hoye gese, khete partesi na.",
    "Place ta clean and hygienic, valo lagse.",
    "Order dite giye onek wait korte holo, system slow.",
    "Beef steak medium bolechilam, kintu well-done dise.",
    "Mishti doi ta fresh na, tok hoye gese.",
    "Everything was awsome, really enjoyed!",
    "Fries gula crispy chilo, but ketchup kom dise.",
    "Tandoori chicken ta majhe majhe raw chilo.",
    "Price onujayi portion onek kom.",
    "Ekdom baje experience, ar ashbo na.",
    "Food quality valo, kintu AC kaj kortesilo na.",
    "Biryani te alu beshi, mangsho kom :/",
    "Cake ta soft and fluffy, khub moja.",
    "Staff ra onek friendly and cooperative.",
    "Lassi ta pani pani, thick na.",
    "Tomader ranna ekdom darun, abar asbo inshAllah.",
    "Pizza crust ta khub hard, cut kortei parlam na.",
    "Fried rice e dim er smell chilo, fresh na mone holo.",
    "Overall experience motamuti, kharap na abar beshi valo o na.",
]


def main():
    print("RESTAURANT REVIEW ANALYZER (Gemini FREE)")
    print("-" * 50)
    print(f"Total reviews: {len(SAMPLE_REVIEWS)}")
    print("Processing...")
    
    start_time = time.time()
    result = analyze_reviews(SAMPLE_REVIEWS)
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    print(f"\nAPI call + processing time: {elapsed_time:.2f} seconds")
    print("\n" + "=" * 50)
    print("RESULT")
    print("=" * 50)
    print(f"Total reviews:    {result.total_reviews}")
    print(f"Kept (analyzed):  {result.kept_reviews}")
    print(f"Ignored:          {result.ignored_reviews}")
    print(f"Complaints found: {len(result.complaints)}")
    
    if result.complaints:
        print("\nCOMPLAINTS EXTRACTED:")
        # Convert to dictionary format: {item: Counter of issues}
        complaints_dict = {}
        for c in result.complaints:
            if c.item not in complaints_dict:
                complaints_dict[c.item] = Counter()
            complaints_dict[c.item][c.issue] += 1
        
        # Print the dictionary format with counts
        for item, issue_counts in complaints_dict.items():
            issues_str = ", ".join(f"{issue} * {count}" for issue, count in issue_counts.items())
            print(f"  {item}: {issues_str}")
    
    # ============================================================
    # JSON OUTPUT FOR BACKEND INTEGRATION
    # ============================================================
    # Build structured JSON for backend team
    complaints_grouped = {}
    for c in result.complaints:
        if c.item not in complaints_grouped:
            complaints_grouped[c.item] = {}
        if c.issue not in complaints_grouped[c.item]:
            complaints_grouped[c.item][c.issue] = {"count": 0, "category": c.category}
        complaints_grouped[c.item][c.issue]["count"] += 1
    
    output_json = {
        "summary": {
            "total_reviews": result.total_reviews,
            "kept_reviews": result.kept_reviews,
            "ignored_reviews": result.ignored_reviews,
            "total_complaints": len(result.complaints),
            "processing_time_seconds": round(elapsed_time, 2)
        },
        "complaints_grouped": complaints_grouped,
        "complaints_raw": [
            {"item": c.item, "issue": c.issue, "category": c.category}
            for c in result.complaints
        ]
    }
    
    # Save to JSON file
    output_file = "complaints_output.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output_json, f, indent=2, ensure_ascii=False)
    
    print(f"\n[Backend] JSON saved to: {output_file}")


if __name__ == "__main__":
    main()
