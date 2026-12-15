import streamlit as st
from pathlib import Path
from PIL import Image
import pandas as pd
import torch
from model import load_model, predict, LABELS, WEIGHTS
from evaluate import evaluate_zip

st.set_page_config(page_title='Satellite Land Classification | Robert Beckham', page_icon='🛰️', layout='wide')
st.title('🛰️ Satellite Land Classification')
st.caption('ROBERT BECKHAM, MBA  |  AI ENGINEERING PORTFOLIO')
st.write('Computer vision • Deep learning • Applied business analytics')

@st.cache_resource
def get_model(path):
    torch.set_num_threads(2)
    return load_model(path)

path = Path(__file__).parent / 'models' / WEIGHTS
home, single, batch, about, developer = st.tabs(['Executive overview', 'AI demonstration', 'Model performance', 'Technical architecture', 'About the developer'])

with home:
    st.header('From satellite imagery to actionable insights')
    st.write('This capstone demonstration uses a hybrid convolutional neural network and Vision Transformer to distinguish agricultural from non-agricultural satellite imagery.')
    a,b,c = st.columns(3)
    a.metric('Local sample accuracy', '100%')
    b.metric('Correct sample predictions', '50 / 50')
    c.metric('Classification categories', '2')
    st.caption('Previously observed local evaluation on 50 course images, not an independent test set. Run Model performance to reproduce the results.')
    st.subheader('Potential business applications')
    a,b,c = st.columns(3)
    a.markdown('**Agricultural monitoring**\n\nSupport screening of imagery for cultivated land.')
    b.markdown('**Land-use analysis**\n\nAssist analysts in organizing satellite imagery for review.')
    c.markdown('**Operational efficiency**\n\nExplore automation of repetitive image classification tasks.')
    st.info('These are potential use cases, not validated production capabilities. Open AI demonstration to upload an image.')

with about:
    st.header('Hybrid CNN–Vision Transformer')
    st.graphviz_chart('digraph { rankdir=LR; node [shape=box, style=rounded]; "64 × 64 RGB" -> "Preprocessing" -> "CNN features" -> "Vision Transformer" -> "Binary classifier" -> "Probabilities"; }')
    st.write('Six convolutional stages, 768-dimensional embedding, three transformer blocks, six attention heads, 64 × 64 RGB input and ImageNet normalization.')
    st.markdown('**Technology:** Python, PyTorch, Pillow, pandas and Streamlit.')
    st.write('Based on IBM AI Engineering capstone coursework. Uses a saved course checkpoint; not a claim of independent model development or independent validation.')
    st.warning('Scores are uncalibrated softmax probabilities. The model is not validated for operational land-use decisions. Course samples may overlap training data.')

with developer:
    st.header('Robert Beckham, MBA')
    st.write('Analytics and operations leader with over 20 years of experience in telecommunications and technology, connecting data, business strategy and executive decision-making.')
    st.markdown('**Education:** MBA in Supply Chain Management; BS in Computer Science.\n\n**Applied AI:** IBM AI Engineering capstone coursework, deep learning, computer vision and model evaluation.')
    st.markdown('[Connect on LinkedIn](https://www.linkedin.com/in/robert-beckham-mba-bba90619)')

model = None
if path.is_file():
    try:
        model = get_model(str(path))
    except Exception as e:
        st.error(f'Model loading failed: {e}')
else:
    st.info(f'Place your saved checkpoint in models/{WEIGHTS} to enable live inference.')

with single:
    st.header('Classify satellite imagery')
    upload = st.file_uploader('Upload a satellite image', type=['png','jpg','jpeg'])
    if upload and model is not None:
        try:
            image = Image.open(upload); image.load()
            a,b = st.columns(2)
            with a: st.image(image, caption='Uploaded image', width=320)
            with b:
                p = predict(model,image); i = max(range(2),key=p.__getitem__)
                st.metric('Predicted class',LABELS[i]); st.metric('Model probability',f'{p[i]:.2%}')
                for label,score in zip(LABELS,p): st.progress(float(score),text=f'{label}: {score:.2%}')
                st.caption('Model probabilities are not calibrated confidence guarantees.')
        except Exception as e: st.error(f'Image prediction failed: {e}')

with batch:
    st.header('Evaluate model performance')
    st.write('Upload a ZIP containing class_0_non_agri/ and class_1_agri/ image folders.')
    archive = st.file_uploader('Labeled image ZIP',type=['zip'])
    if archive and st.button('Evaluate images', disabled=model is None):
        try:
            with st.spinner('Evaluating images…'): rows = evaluate_zip(model,archive)
            df = pd.DataFrame(rows)
            if df.empty: raise ValueError('No labeled images found.')
            st.session_state['evaluation'] = df
        except Exception as e:
            st.session_state.pop('evaluation',None)
            st.error(f'Evaluation failed: {e}')
    if 'evaluation' in st.session_state:
        df = st.session_state['evaluation']
        cm = pd.crosstab(df.actual,df.predicted).reindex(index=LABELS,columns=LABELS,fill_value=0)
        metrics = []
        for label in LABELS:
            tp = cm.loc[label,label]; predicted = cm[label].sum(); actual = cm.loc[label].sum()
            precision = tp/predicted if predicted else 0
            recall = tp/actual if actual else 0
            f1 = 2*precision*recall/(precision+recall) if precision+recall else 0
            metrics.append({'Class':label,'Precision':precision,'Recall':recall,'F1':f1,'Support':actual})
        scores = pd.DataFrame(metrics)
        cols = st.columns(5)
        for col,(name,value) in zip(cols,[('Images',len(df)),('Accuracy',f'{df.correct.mean():.2%}'),('Macro precision',f'{scores.Precision.mean():.2%}'),('Macro recall',f'{scores.Recall.mean():.2%}'),('Macro F1',f'{scores.F1.mean():.2%}')]): col.metric(name,value)
        st.subheader('Confusion matrix — actual rows, predicted columns')
        st.dataframe(cm.style.format('{:d}').map(lambda v: 'background-color: #166534; color: white' if v else 'background-color: #eeeeee; color: #333333'), use_container_width=True)
        st.subheader('Per-class metrics')
        st.dataframe(scores.style.format({'Precision':'{:.2%}','Recall':'{:.2%}','F1':'{:.2%}'}),hide_index=True)
        st.subheader('Individual predictions')
        st.dataframe(df)
        st.download_button('Download predictions',df.to_csv(index=False),'predictions.csv','text/csv')
        st.caption('Results reflect the last completed evaluation. Course samples are not an independent test set. Undefined per-class metrics are reported as zero.')
