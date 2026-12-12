# Synthetic grocery search traffic: ~80% short terms (1-5 words, mostly 1-3, e.g. "milk", "organic bananas"),
# ~10% long-tail AI-search questions ("help me plan for taco night") and ~10% agentic requests ("find deals this week").
# Sampled with repeats, like real traffic.
import json, random, sys
rng = random.Random(1)
products = """milk|eggs|butter|yogurt|greek yogurt|cheese|cheddar cheese|cream cheese|sour cream|bread|bagels|tortillas|bananas|apples|
strawberries|blueberries|grapes|avocados|lemons|limes|tomatoes|potatoes|onions|garlic|carrots|broccoli|spinach|lettuce|salad|cucumbers|
peppers|mushrooms|corn|chicken|chicken breast|chicken thighs|ground beef|ground turkey|bacon|steak|pork chops|salmon|shrimp|hot dogs|
turkey|ham|pasta|spaghetti|rice|pasta sauce|peanut butter|jelly|cereal|oatmeal|flour|sugar|olive oil|beans|black beans|soup|
mac and cheese|pizza|frozen pizza|ice cream|coffee|k cups|tea|orange juice|water|sparkling water|soda|beer|wine|chips|salsa|
crackers|popcorn|cookies|granola bars|nuts|chocolate|candy|paper towels|toilet paper|dish soap|detergent|trash bags|diapers|
dog food|cat litter|shampoo|toothpaste|vitamins|hummus|guacamole|tofu|cake|flowers|ice|taco seasoning|taco shells|salsa verde""".replace("\n", "").split("|")
mods = "organic|gluten free|low fat|sugar free|keto|vegan|fresh|frozen|family pack|store brand|unsweetened|whole|large|spicy|lactose free|cage free|boneless|shredded|sliced".split("|")
sizes = "1 gallon|12 pack|24 pack|32 oz|2 lb|5 lb|dozen".split("|")
long_tail = [
    "help me plan for taco night", "what do i need for taco tuesday for 6 people", "easy dinner ideas for a family of four",
    "healthy breakfast ideas under 20 dollars", "what should i buy for a kids birthday party", "gluten free snacks for school lunches",
    "ingredients for chicken alfredo", "what goes well with grilled salmon", "cheap meal prep for the week",
    "best wine to pair with steak dinner", "what do i need to make lasagna from scratch", "vegetarian dinner ideas for tonight",
    "snacks for a super bowl party", "how much turkey for 12 people thanksgiving", "keto friendly desserts",
    "what to buy for a picnic", "high protein snacks for after the gym", "dairy free alternatives to milk and cheese",
    "help me make a grocery list for the week", "quick lunch ideas for work", "what spices do i need for curry",
    "ingredients for homemade pizza", "baby food for a 6 month old", "what do i need for a camping trip",
    "low sodium options for heart health", "how to make guacamole", "budget friendly family dinners",
    "what fruits are in season right now", "breakfast for a crowd of 10", "cookout essentials for the fourth of july",
]
agentic = [
    "find deals this week", "whats on sale this week", "add milk and eggs to my cart", "reorder my last order",
    "build a cart for taco night under 50 dollars", "schedule pickup for tomorrow morning", "compare prices for paper towels",
    "find coupons for diapers", "is ground beef in stock at my store", "add everything for spaghetti dinner to my cart",
    "show my digital coupons", "find the cheapest coffee per ounce", "switch my delivery to saturday",
    "add my usual weekly groceries", "find deals on meat this weekend", "clip all coupons for cereal",
    "what did i buy last time", "find substitutes for out of stock items", "track my delivery", "find bogo deals",
]
out = []
for _ in range(int(sys.argv[2])):
    r = rng.random()
    if r < 0.10:
        out.append(rng.choice(long_tail)); continue
    if r < 0.20:
        out.append(rng.choice(agentic)); continue
    parts = []
    if rng.random() < 0.30: parts.append(rng.choice(mods))
    parts.append(rng.choice(products))
    if rng.random() < 0.10: parts.append(rng.choice(sizes))
    out.append(" ".join(parts))
with open(sys.argv[1], "w") as f:
    for t in out: f.write(json.dumps({"message": t}) + "\n")
print(len(out), "queries, e.g.:", out[:10])
