"""
Runs sampathkethineedi/industry-classification in its actual trained mode
(direct classification into its own 62 GICS-style labels) on the same 21
benchmark cases, mapping predictions to our sector taxonomy for comparison.
This is the model's intended use, unlike the mean-pooled-embedding
experiment in the other scripts.
"""

import json
import os
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "sampathkethineedi_industry-classification_clf")

# GICS-style label -> our 20-sector taxonomy. Several of our ground-truth
# sectors (Education, Agriculture & Farming, general Transportation &
# Logistics, Legal/Professional Services as a category, Public Sector &
# Government/Nonprofit) have no corresponding GICS label at all -- this
# model's vocabulary is oriented at publicly-traded equity-research sectors,
# not general SMB classification, so those cases are structurally unwinnable
# here regardless of model quality.
LABEL_TO_SECTOR = {
    "Advertising": "Marketing & Advertising",
    "Aerospace & Defense": "Manufacturing & Industrials",
    "Apparel Retail": "Retail",
    "Apparel, Accessories & Luxury Goods": "Retail",
    "Application Software": "Information Technology",
    "Asset Management & Custody Banks": "Financial Services",
    "Auto Parts & Equipment": "Automotive",
    "Biotechnology": "Pharmaceuticals & Biotechnology",
    "Building Products": "Construction & Materials",
    "Casinos & Gaming": "Hospitality",
    "Commodity Chemicals": "Manufacturing & Industrials",
    "Communications Equipment": "Telecommunications",
    "Construction & Engineering": "Construction & Materials",
    "Construction Machinery & Heavy Trucks": "Manufacturing & Industrials",
    "Consumer Finance": "Financial Services",
    "Data Processing & Outsourced Services": "Information Technology",
    "Diversified Metals & Mining": "Manufacturing & Industrials",
    "Diversified Support Services": "Professional Services",
    "Electric Utilities": "Utilities & Energy",
    "Electrical Components & Equipment": "Manufacturing & Industrials",
    "Electronic Equipment & Instruments": "Manufacturing & Industrials",
    "Environmental & Facilities Services": "Professional Services",
    "Gold": "Manufacturing & Industrials",
    "Health Care Equipment": "Healthcare",
    "Health Care Facilities": "Healthcare",
    "Health Care Services": "Healthcare",
    "Health Care Supplies": "Healthcare",
    "Health Care Technology": "Healthcare",
    "Homebuilding": "Construction & Materials",
    "Hotels, Resorts & Cruise Lines": "Hospitality",
    "Human Resource & Employment Services": "Professional Services",
    "IT Consulting & Other Services": "Information Technology",
    "Industrial Machinery": "Manufacturing & Industrials",
    "Integrated Telecommunication Services": "Telecommunications",
    "Interactive Media & Services": "Media, Publishing & Entertainment",
    "Internet & Direct Marketing Retail": "Retail",
    "Internet Services & Infrastructure": "Information Technology",
    "Investment Banking & Brokerage": "Financial Services",
    "Leisure Products": "Consumer Goods & Services",
    "Life Sciences Tools & Services": "Pharmaceuticals & Biotechnology",
    "Movies & Entertainment": "Media, Publishing & Entertainment",
    "Oil & Gas Equipment & Services": "Utilities & Energy",
    "Oil & Gas Exploration & Production": "Utilities & Energy",
    "Oil & Gas Refining & Marketing": "Utilities & Energy",
    "Oil & Gas Storage & Transportation": "Utilities & Energy",
    "Packaged Foods & Meats": "Consumer Goods & Services",
    "Personal Products": "Consumer Goods & Services",
    "Pharmaceuticals": "Pharmaceuticals & Biotechnology",
    "Property & Casualty Insurance": "Financial Services",
    "Real Estate Operating Companies": "Real Estate",
    "Regional Banks": "Financial Services",
    "Research & Consulting Services": "Professional Services",
    "Restaurants": "Hospitality",
    "Semiconductors": "Manufacturing & Industrials",
    "Specialty Chemicals": "Manufacturing & Industrials",
    "Specialty Stores": "Retail",
    "Steel": "Manufacturing & Industrials",
    "Systems Software": "Information Technology",
    "Technology Distributors": "Information Technology",
    "Technology Hardware, Storage & Peripherals": "Information Technology",
    "Thrifts & Mortgage Finance": "Financial Services",
    "Trading Companies & Distributors": "Professional Services",
}

UNREACHABLE_SECTORS = {"Education", "Agriculture & Farming", "Transportation & Logistics", "Public Sector & Government"}


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()

    with open("/tmp/model_compare_cases.json") as f:
        cases = json.load(f)

    from build_optimization_cache import GROUND_TRUTH

    correct = 0
    reachable_total = 0
    reachable_correct = 0
    print(f"{'case':<52} {'gt':<28} {'predicted label':<40} {'-> sector':<28} match\n")
    for name, content in cases.items():
        gt = GROUND_TRUTH[name]
        enc = tokenizer(content, truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad():
            logits = model(**enc).logits
        pred_id = int(torch.argmax(logits, dim=1)[0])
        pred_label = model.config.id2label[pred_id]
        pred_sector = LABEL_TO_SECTOR.get(pred_label, "Unmapped")

        is_match = pred_sector == gt
        correct += is_match
        reachable = gt not in UNREACHABLE_SECTORS
        if reachable:
            reachable_total += 1
            reachable_correct += is_match

        flag = "OK" if is_match else ("N/A-unreachable" if not reachable else "X")
        print(f"{name[:50]:<52} {gt:<28} {pred_label:<40} {pred_sector:<28} {flag}")

    n = len(cases)
    print(f"\nOverall: {correct}/{n} = {correct/n:.3f}")
    print(f"Excluding structurally-unreachable ground truths: {reachable_correct}/{reachable_total} = {reachable_correct/reachable_total:.3f}")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
