"""CLI script to generate synthetic train/val/test datasets from clean corpora."""
import argparse
import os
from src.corruption.english_corruptor import EnglishCorruptor
from src.corruption.indic_corruptor import IndicCorruptor
from src.training.dataset import OCRCorrectionDataset, generate_synthetic_split

SAMPLE_ENGLISH_CORPUS = [
    "The financial audit report was submitted on Tuesday afternoon.",
    "Invoice #94821 for services rendered between January and March.",
    "Artificial intelligence transforms optical character recognition systems.",
    "The patient was prescribed 50mg of amoxicillin twice daily.",
    "Government regulations require all historical court records to be digitized.",
    "Quarterly revenue grew by 14.5% compared to the prior fiscal year.",
    "Please verify the account holder name and billing address before proceeding.",
    "Machine learning models require robust synthetic data generation pipelines.",
    "Standard OCR software struggles with noisy scans, ligatures, and broken fonts.",
    "Post-correction seq2seq architectures significantly reduce character error rates.",
    "The total amount due is $1,250.75 payable within thirty calendar days.",
    "All legal documentation must comply with national privacy compliance standards.",
]

SAMPLE_TAMIL_CORPUS = [
    "தமிழ்நாடு இந்தியாவின் தென் பகுதியில் அமைந்துள்ள ஒரு முன்னோடி மாநிலமாகும்.",
    "சென்னை தமிழ்நாட்டின் தலைநகரமாகவும் மிகப்பெரிய தொழில் நகரமாகவும் திகழ்கிறது.",
    "இயந்திர கற்றல் தொழில்நுட்பம் ஆவணங்களை டிஜிட்டல் முறையில் மாற்ற உதவுகிறது.",
    "பண்டைய தமிழ் இலக்கியங்கள் சங்க காலத்தில் இயற்றப்பட்ட சிறப்பு வாய்ந்தவை.",
    "கணினி வழி தமிழ் எழுத்துணறி மென்பொருள்கள் பிழைகளை திருத்த பயன்படுகின்றன.",
    "மருத்துவ அறிக்கைகள் மற்றும் அரசாங்க பதிவேடுகள் துல்லியமாக பாதுகாக்கப்பட வேண்டும்.",
    "தொழில்நுட்ப வளர்ச்சியால் மொழியியல் ஆய்வுகள் புதிய பரிமாணத்தை எட்டியுள்ளன.",
    "கல்வி மற்றும் வேலைவாய்ப்புகளில் தகவல் தொடர்பு சாதனம் முக்கிய பங்கு வகிக்கிறது.",
]

SAMPLE_HINDI_CORPUS = [
    "भारत विविध संस्कृतियों और भाषाओं का एक विशाल लोकतांत्रिक देश है।",
    "कृत्रिम बुद्धिमत्ता और मशीन लर्निंग से दस्तावेज़ डिजिटलीकरण आसान हो गया है।",
    "ऑप्टिकल कैरेक्टर रिकॉग्निशन तकनीक पुरानी पुस्तकों को डिजिटल रूप देती है।",
    "सभी सरकारी अभिलेखों और कानूनी दस्तावेजों का सुरक्षित डिजिटलीकरण आवश्यक है।",
    "भाषा प्रसंस्करण मॉडल त्रुटियों को सुधारने में अत्यधिक प्रभावी सिद्ध होते हैं।",
    "चिकित्सा क्षेत्र में डिजिटल नुस्खे और परीक्षण रिपोर्ट सुरक्षित रखी जाती हैं।",
]

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic OCR datasets.")
    parser.add_argument("--lang", type=str, default="en", choices=["en", "tam", "hin", "all"])
    parser.add_argument("--out_dir", type=str, default="data/synthetic")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    languages = ["en", "tam", "hin"] if args.lang == "all" else [args.lang]

    for lang in languages:
        if lang == "en":
            corruptor = EnglishCorruptor(seed=args.seed)
            corpus = SAMPLE_ENGLISH_CORPUS
        elif lang == "tam":
            corruptor = IndicCorruptor(lang="tam", seed=args.seed)
            corpus = SAMPLE_TAMIL_CORPUS
        else:
            corruptor = IndicCorruptor(lang="hin", seed=args.seed)
            corpus = SAMPLE_HINDI_CORPUS

        # Multiply corpus for realistic splits
        extended_corpus = corpus * 10
        n_total = len(extended_corpus)
        n_train = int(n_total * 0.7)
        n_val = int(n_total * 0.15)

        train_lines = extended_corpus[:n_train]
        val_lines = extended_corpus[n_train:n_train + n_val]
        test_lines = extended_corpus[n_train + n_val:]

        train_data = generate_synthetic_split(train_lines, corruptor, identity_prob=0.10)
        val_data = generate_synthetic_split(val_lines, corruptor, identity_prob=0.10)
        test_data = generate_synthetic_split(test_lines, corruptor, identity_prob=0.0)

        OCRCorrectionDataset(train_data).save_jsonl(os.path.join(args.out_dir, f"train_{lang}.jsonl"))
        OCRCorrectionDataset(val_data).save_jsonl(os.path.join(args.out_dir, f"val_{lang}.jsonl"))
        OCRCorrectionDataset(test_data).save_jsonl(os.path.join(args.out_dir, f"test_{lang}.jsonl"))

        print(f"[{lang.upper()}] Generated: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}")

if __name__ == "__main__":
    main()
