import os
import time
from icrawler.builtin import BingImageCrawler

SEARCH_GROUPS = {
    "vegetables": {
        "root_veg": [
            "potato aloo", "sweet potato shakarkand", "ginger adrak",
            "turmeric root kacchi haldi", "taro root arvi", "carrot gajar"
        ],
        "gourds_melons": [
            "bottle gourd lauki", "ridge gourd turai", "bitter gourd karela",
            "pumpkin kaddu", "ash gourd petha"
        ],
        "pods_solanaceous": [
            "tomato tamatar", "brinjal baingan", "ladyfinger bhindi",
            "green peas matar", "capsicum bell pepper"
        ]
    },
    "grains_pulses": {
        "rice_varieties": [
            "basmati rice", "sona masuri rice", "brown rice", "poha flattened rice"
        ],
        "lentils_pulses": [
            "toor dal yellow", "moong dal green yellow", "masoor dal orange red",
            "chana dal split chickpeas", "urad dal black white"
        ],
        "whole_legumes": [
            "chickpeas kabuli chana", "kidney beans rajma", "black eyed peas lobia"
        ]
    },
    "rejects_nonfood": {
        "industrial_noise": ["stainless steel spoon", "kitchen knife", "blue nitrile gloves"]
    }
}

def collect_images(hierarchy, img_per_scenario=100):
    """
    Constructs a Deep Hierarchical Dataset on your PC.
    Structure: Category -> Item -> Scenario (Dirty/Bulk/Close-up)
    """
    base_dir = "raw_images"

    for parent, categories in hierarchy.items():
        for category, items in categories.items():
            category_path = os.path.join(base_dir, parent, category)

            for item in items:
                item_name = item.replace(" ", "_")
                item_path = os.path.join(category_path, item_name)

                if parent == "grains_pulses":
                    scenarios = [f"{item} closeup", f"spilled {item}", f"bulk {item} sack"]
                elif parent == "vegetables":
                    scenarios = [f"raw {item}", f"dirty {item} kitchen", f"sliced {item}"]
                else: # Rejects/Non-food
                    scenarios = [f"{item} kitchen realistic"]

                for scenario in scenarios:
                    scenario_folder = scenario.replace(" ", "_")
                    final_dir = os.path.join(item_path, scenario_folder)

                    if not os.path.exists(final_dir):
                        os.makedirs(final_dir)

                    print(f"📡 SCRAPING: {parent} -> {category} -> {item_name} | {scenario}")

                    crawler = BingImageCrawler(downloader_threads=4, storage={'root_dir': final_dir})

                    search_query = f"{scenario} raw realistic industrial kitchen"
                    crawler.crawl(keyword=search_query, max_num=img_per_scenario)

                    time.sleep(0.5)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Collect candidate images for manual review")
    parser.add_argument("--limit", type=int, default=10, help="Maximum images per search query")
    collect_images(SEARCH_GROUPS, parser.parse_args().limit)
