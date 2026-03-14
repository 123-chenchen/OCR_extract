import os
import sys
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = r"C:\Users\ASUS\OneDrive\Documents\CV\models\layoutlmv3_finetuned"

LABELS = [
    "O",
    "B-COMPANY","I-COMPANY",
    "B-ADDRESS","I-ADDRESS",
    "B-DATE","I-DATE",
    "B-TOTAL","I-TOTAL",
]

ID2LABEL = {i:v for i,v in enumerate(LABELS)}


def normalize_box(bbox, width, height):
    x1,y1,x2,y2 = bbox

    return [
        int(1000*x1/width),
        int(1000*y1/height),
        int(1000*x2/width),
        int(1000*y2/height)
    ]


# ==============================
# READ OCR TXT
# ==============================

def read_ocr_txt(txt_path):

    words = []
    boxes = []

    with open(txt_path,"r",encoding="utf-8") as f:

        for line in f:

            line=line.strip()

            if not line:
                continue

            parts=line.split(",")

            x1=int(parts[0])
            y1=int(parts[1])
            x2=int(parts[2])
            y2=int(parts[3])
            x3=int(parts[4])
            y3=int(parts[5])
            x4=int(parts[6])
            y4=int(parts[7])

            text=",".join(parts[8:]).strip()

            words.append(text)

            boxes.append([x1,y1,x3,y3])

    return words,boxes


# ==============================
# LOAD MODEL
# ==============================

def load_model():

    import torch
    from transformers import AutoProcessor, LayoutLMv3ForTokenClassification

    processor = AutoProcessor.from_pretrained(MODEL_DIR,apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(MODEL_DIR)

    device="cuda" if torch.cuda.is_available() else "cpu"

    model.to(device)
    model.eval()

    return processor,model,device


# ==============================
# TOKEN -> WORD
# ==============================

def collapse_tokens(words,pred_ids,word_ids):

    final_words=[]
    final_labels=[]

    prev=None

    for idx,word_id in enumerate(word_ids):

        if word_id is None:
            continue

        if word_id!=prev:

            final_words.append(words[word_id])
            final_labels.append(ID2LABEL[pred_ids[idx]])

        prev=word_id

    return final_words,final_labels


# ==============================
# ENTITY COLLECT
# ==============================

def collect_entities(words,labels):

    results={
        "company":"",
        "address":"",
        "date":"",
        "total":""
    }

    cur_type=None
    cur_tokens=[]

    def flush():
        nonlocal cur_type,cur_tokens

        if cur_type and cur_tokens:

            txt=" ".join(cur_tokens)

            key=cur_type.lower()

            if key in results:
                results[key]+=(" "+txt)

        cur_type=None
        cur_tokens=[]

    for w,l in zip(words,labels):

        if l=="O":
            flush()
            continue

        if l.startswith("B-"):

            flush()

            cur_type=l[2:]
            cur_tokens=[w]

        elif l.startswith("I-"):

            if cur_type==l[2:]:
                cur_tokens.append(w)
            else:
                flush()
                cur_type=l[2:]
                cur_tokens=[w]

    flush()

    for k in results:
        results[k]=results[k].strip()

    return results


def postprocess_tokens(words, labels):
    """
    Fix BIO tag errors và làm sạch token
    """

    new_words = []
    new_labels = []

    prev_type = None

    for w, l in zip(words, labels):

        if l == "O":
            new_words.append(w)
            new_labels.append(l)
            prev_type = None
            continue

        tag, ent = l.split("-")

        # fix I- tag without B-
        if tag == "I" and prev_type != ent:
            l = "B-" + ent

        prev_type = ent

        new_words.append(w)
        new_labels.append(l)

    return new_words, new_labels


# ==============================
# PREDICT
# ==============================

def predict(image_path,ocr_txt):

    import torch
    from PIL import Image
    import cv2

    processor,model,device=load_model()

    words,boxes=read_ocr_txt(ocr_txt)

    img=cv2.imread(image_path)

    h,w=img.shape[:2]

    boxes=[normalize_box(b,w,h) for b in boxes]

    image=Image.open(image_path).convert("RGB")

    encoding=processor(
        images=image,
        text=words,
        boxes=boxes,
        truncation=True,
        padding="max_length",
        max_length=512,
        return_tensors="pt"
    )

    word_ids=encoding.word_ids(batch_index=0)

    inputs={k:v.to(device) for k,v in encoding.items()}

    with torch.no_grad():

        outputs=model(**inputs)

        logits=outputs.logits

        pred_ids=torch.argmax(logits,dim=-1).squeeze().tolist()

    final_words,final_labels=collapse_tokens(words,pred_ids,word_ids)

        # token postprocessing
    final_words,final_labels=postprocess_tokens(final_words,final_labels)

    entities=collect_entities(final_words,final_labels)

    return final_words,final_labels,entities

# ==============================
# MAIN
# ==============================

def main():

    image_path="normalized.png"
    ocr_txt="ocr_result.txt"

    words,labels,entities=predict(image_path,ocr_txt)

    print("\nTOKEN PREDICTIONS")
    print("----------------")

    for w,l in zip(words,labels):
        print(f"{w:20s} -> {l}")

    print("\nENTITY JSON")
    print("-----------")

    print(json.dumps(entities,indent=4,ensure_ascii=False))


if __name__=="__main__":
    main()