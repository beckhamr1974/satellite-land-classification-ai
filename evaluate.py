import zipfile,io,argparse,csv
from PIL import Image
from model import predict,load_model,LABELS

def evaluate_zip(model,archive):
    rows=[]
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            parts=item.filename.split('/')
            if len(parts)<2 or not item.filename.lower().endswith(('.png','.jpg','.jpeg')): continue
            label={'class_0_non_agri':0,'class_1_agri':1}.get(parts[-2])
            if label is None: continue
            if item.file_size>20_000_000 or len(rows)>=500: raise ValueError('Batch limit exceeded (500 images, 20 MB each).')
            with Image.open(io.BytesIO(z.read(item))) as image: p=predict(model,image)
            i=max(range(2),key=p.__getitem__)
            rows.append(dict(image=item.filename,actual=LABELS[label],predicted=LABELS[i],probability=p[i],correct=i==label))
    if not rows: raise ValueError('No labeled images found.')
    return rows

if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    parser=argparse.ArgumentParser(); parser.add_argument('weights'); parser.add_argument('archive'); parser.add_argument('--output',default='predictions.csv'); args=parser.parse_args()
    rows=evaluate_zip(load_model(args.weights),args.archive)
    with open(args.output,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(f'{sum(r["correct"] for r in rows)}/{len(rows)} correct')
