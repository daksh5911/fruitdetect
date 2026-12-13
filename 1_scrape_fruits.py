import os
from icrawler.builtin import BingImageCrawler

FRUITS = {
    "Red_Apple": "fresh red apple fruit isolated white background close up",
    "Yellow_Banana": "fresh yellow banana fruit close up",
    "Ripe_Mango": "fresh ripe mango fruit whole close up",
    "Fresh_Orange": "fresh orange fruit whole close up",
    "Whole_Watermelon": "fresh whole green watermelon fruit close up"
}

BASE_DIR = "raw_dataset"
os.makedirs(BASE_DIR, exist_ok=True)

for folder_name, query in FRUITS.items():
    save_dir = os.path.join(BASE_DIR, folder_name)
    os.makedirs(save_dir, exist_ok=True)
    print(f"\n--- Scraping images for: {folder_name} ---")
    
    crawler = BingImageCrawler(
        feeder_threads=2,
        parser_threads=2,
        downloader_threads=4,
        storage={"root_dir": save_dir}
    )
    crawler.crawl(keyword=query, max_num=90, min_size=(300, 300))

print("\nScraping complete! Check the 'raw_dataset' folder.")