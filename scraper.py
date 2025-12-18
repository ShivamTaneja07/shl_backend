import requests
from bs4 import BeautifulSoup
import pandas as pd
import time

def scrape_shl_catalog():
    url = "https://www.shl.com/products/product-catalog/"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }

    print("Fetching SHL Catalog...")
    response = requests.get(url, headers=headers)
    
    if response.status_code != 200:
        print(f"Failed to retrieve page. Status code: {response.status_code}")
        return

    soup = BeautifulSoup(response.text, 'html.parser')
    assessments = []
    
    rows = soup.find_all('tr') # Targeting table rows in the catalog
    
    for row in rows:
        cols = row.find_all('td')
        if len(cols) >= 2:
            name_tag = cols[0].find('a')
            if name_tag:
                name = name_tag.text.strip()
                link = name_tag['href']
                # Ensure link is absolute
                if not link.startswith('http'):
                    link = "https://www.shl.com" + link
                
                test_type = cols[1].text.strip()
                
                assessments.append({
                    "name": name,
                    "url": link,
                    "test_type": test_type,
                    "description": "", # We'll fill this in the next pass
                    "duration": 0
                })

    print(f"Found {len(assessments)} assessments. Starting deep scrape...")
    df = pd.DataFrame(assessments)
    df.to_csv("app/data/shl_catalog.csv", index=False)
    print("Scraping complete. Data saved to app/data/shl_catalog.csv")

if __name__ == "__main__":
    scrape_shl_catalog()