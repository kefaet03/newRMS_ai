"""
Probabilistic Food Recommendation Engine
Uses conditional probability to recommend food items based on order history.
"""

from collections import defaultdict
from typing import List, Set


orders = {
    "ORD1001": ["Kacchi Biryani", "Borhani", "Chicken Roast"],
    "ORD1002": ["Beef Tehari", "Chicken Reshmi Kebab", "Firni"],
    "ORD1003": ["Butter Chicken", "Garlic Naan", "Chicken Tikka Masala", "Mango Lassi"],
    "ORD1004": ["Morog Polao", "Beef Bhuna", "Plain Rice", "Salad"],
    "ORD1005": ["Shorshe Ilish", "Steamed Rice", "Dal", "Begun Bharta"],
    "ORD1006": ["Chicken Burger", "French Fries", "Coke"],
    "ORD1007": ["BBQ Chicken Pizza", "Chicken Wings", "Cold Coffee"],
    "ORD1008": ["Beef Steak", "Mashed Potato", "Sauteed Vegetables", "Lemonade"],
    "ORD1009": ["Chicken Alfredo Pasta", "Garlic Bread", "Chocolate Milkshake"],
    "ORD1010": ["Falooda", "Fuchka", "Chotpoti"],
    "ORD1011": ["Mixed Fried Rice", "Thai Soup", "Chicken Fry"],
    "ORD1012": ["Grilled Chicken Sandwich", "Onion Rings", "Iced Tea"],
    "ORD1013": ["Beef Kala Bhuna", "Tandoori Roti", "Borhani"],
    "ORD1014": ["Prawn Malai Curry", "Polao Rice", "Green Salad"],
    "ORD1015": ["Cheese Pasta", "BBQ Chicken Wrap", "Mocha Coffee"]
}


class FoodRecommendationEngine:
    def __init__(self, order_history: dict):
        """
        Initialize the recommendation engine with order history.
        
        Args:
            order_history: Dictionary mapping order IDs to list of items ordered
        """
        self.order_history = order_history
        self.item_frequency = defaultdict(int)  # P(item) numerator
        self.co_occurrence = defaultdict(lambda: defaultdict(int))  # P(item_j | item_i)
        self.total_orders = len(order_history)
        
        self._build_probability_model()
    
    def _build_probability_model(self):
        """
        Build the probability model from order history.
        Calculates:
        - Item frequency: How often each item appears
        - Co-occurrence: How often item_j appears with item_i
        """
        for order_id, items in self.order_history.items():
            # Count individual item frequencies
            for item in items:
                self.item_frequency[item] += 1
            
            # Count co-occurrences (bidirectional)
            for i, item_i in enumerate(items):
                for j, item_j in enumerate(items):
                    if i != j:
                        self.co_occurrence[item_i][item_j] += 1
    
    def get_item_probability(self, item: str) -> float:
        """
        Calculate P(item) - probability of an item being ordered.
        
        Args:
            item: The food item
            
        Returns:
            Probability of the item appearing in an order
        """
        return self.item_frequency[item] / self.total_orders
    
    def get_conditional_probability(self, item_j: str, given_item_i: str) -> float:
        """
        Calculate P(item_j | item_i) - probability of ordering item_j given item_i is ordered.
        
        Uses: P(item_j | item_i) = count(item_j with item_i) / count(item_i)
        
        Args:
            item_j: The item we want to predict
            given_item_i: The item that is already ordered
            
        Returns:
            Conditional probability
        """
        if self.item_frequency[given_item_i] == 0:
            return 0.0
        return self.co_occurrence[given_item_i][item_j] / self.item_frequency[given_item_i]
    
    def get_combined_conditional_probability(self, candidate: str, given_items: Set[str]) -> float:
        """
        Calculate combined conditional probability given multiple items.
        Uses average of conditional probabilities from each given item.
        
        P(candidate | items) ≈ avg(P(candidate | item) for item in items)
        
        Args:
            candidate: The candidate item to recommend
            given_items: Set of items already selected
            
        Returns:
            Combined conditional probability
        """
        if not given_items:
            return self.get_item_probability(candidate)
        
        total_prob = 0.0
        for item in given_items:
            total_prob += self.get_conditional_probability(candidate, item)
        
        return total_prob / len(given_items)
    
    def recommend(self, n: int, already_ordered: List[str] = None) -> List[str]:
        """
        Recommend n food items based on conditional probability.
        
        Algorithm:
        1. If no items are ordered yet, start with the highest probability item
        2. For subsequent items, select the one with highest conditional probability
           given the already recommended/ordered items
        
        Args:
            n: Number of items to recommend
            already_ordered: Optional list of items already ordered by the customer
            
        Returns:
            List of n recommended items
        """
        if already_ordered is None:
            already_ordered = []
        
        recommendations = []
        selected: Set[str] = set(already_ordered)
        all_items = set(self.item_frequency.keys())
        
        for _ in range(n):
            # Get candidate items (not already selected)
            candidates = all_items - selected
            
            if not candidates:
                break  # No more items to recommend
            
            best_item = None
            best_prob = -1.0
            
            for candidate in candidates:
                if selected:
                    # Use conditional probability given already selected items
                    prob = self.get_combined_conditional_probability(candidate, selected)
                else:
                    # Use marginal probability for the first item
                    prob = self.get_item_probability(candidate)
                
                if prob > best_prob:
                    best_prob = prob
                    best_item = candidate
            
            if best_item:
                recommendations.append(best_item)
                selected.add(best_item)
        
        return recommendations
    
    def print_statistics(self):
        """Print statistics about the model."""
        print("=" * 60)
        print("FOOD RECOMMENDATION ENGINE - STATISTICS")
        print("=" * 60)
        print(f"\nTotal Orders: {self.total_orders}")
        print(f"Unique Items: {len(self.item_frequency)}")
        
        # Top 10 most frequent items
        # print("\n--- Top 10 Most Ordered Items ---")
        # sorted_items = sorted(
        #     self.item_frequency.items(), 
        #     key=lambda x: x[1], 
        #     reverse=True
        # )[:10]
        # for i, (item, count) in enumerate(sorted_items, 1):
        #     prob = self.get_item_probability(item)
        #     print(f"{i}. {item}: {count} orders (P = {prob:.2%})")
        
        # Sample conditional probabilities
        # print("\n--- Sample Conditional Probabilities ---")
        # sample_items = ["Borhani", "Garlic Naan", "French Fries"]
        # for item in sample_items:
        #     if item in self.item_frequency:
        #         print(f"\nGiven '{item}' is ordered:")
        #         conditionals = []
        #         for other_item in self.item_frequency:
        #             if other_item != item:
        #                 prob = self.get_conditional_probability(other_item, item)
        #                 if prob > 0:
        #                     conditionals.append((other_item, prob))
                
        #         conditionals.sort(key=lambda x: x[1], reverse=True)
        #         for other_item, prob in conditionals[:5]:
        #             print(f"  P({other_item} | {item}) = {prob:.2%}")


def recommend_items(already_ordered: List[str]) -> List[str]:
    """
    Recommend top 3 items based on what the customer has already ordered.
    Always returns exactly 3 recommendations regardless of how many items are ordered.
    
    Args:
        already_ordered: List of items already ordered by the customer
        
    Returns:
        List of 3 recommended items
    """
    engine = FoodRecommendationEngine(orders)
    return engine.recommend(3, already_ordered)


if __name__ == "__main__":
    # Create the recommendation engine
    engine = FoodRecommendationEngine(orders)
    
    # Print statistics
    engine.print_statistics()

    print("\n--- Customer ordered 1 item: ['Kacchi Biryani'] ---")
    recommendations = recommend_items(["Kacchi Biryani"])
    print("Top 3 Recommendations:")
    for i, item in enumerate(recommendations, 1):
        print(f"  {i}. {item}")
    
    # Customer ordered 2 items
    print("\n--- Customer ordered 2 items: ['French Fries', 'Coke'] ---")
    recommendations = recommend_items(["French Fries", "Coke"])
    print("Top 3 Recommendations:")
    for i, item in enumerate(recommendations, 1):
        print(f"  {i}. {item}")
    
    # Customer ordered 3 items
    print("\n--- Customer ordered 3 items: ['Butter Chicken', 'Garlic Naan', 'Mango Lassi'] ---")
    recommendations = recommend_items(["Butter Chicken", "Garlic Naan", "Mango Lassi"])
    print("Top 3 Recommendations:")
    for i, item in enumerate(recommendations, 1):
        print(f"  {i}. {item}")
    
    # Customer ordered 4 items
    print("\n--- Customer ordered 4 items: ['Shorshe Ilish', 'Steamed Rice', 'Dal', 'Begun Bharta'] ---")
    recommendations = recommend_items(["Shorshe Ilish", "Steamed Rice", "Dal", "Begun Bharta"])
    print("Top 3 Recommendations:")
    for i, item in enumerate(recommendations, 1):
        print(f"  {i}. {item}")
