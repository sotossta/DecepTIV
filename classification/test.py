import argparse
import os
import yaml
import torch
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
                             f1_score, precision_score)
import torch.nn.functional as F
from collections import defaultdict
from tqdm import tqdm
import numpy as np
from prepare_data import get_dataloaders_testing
from utils import (load_model_from_config, init_seed, load_checkpoint, EER,
                     get_pert_function, get_pert_parameter, save_results, get_model_name)
import pandas as pd

def get_predictions(args,model,loader):

    model.eval()
    predictions = []
    true_labels = []
    video_ids = []
    with torch.no_grad():
            for batch_idx, data in enumerate(tqdm(loader)):  

                x = data['img'].cuda()
                labels = data['label'].cuda()
                y = model(x)
                y_probs = y['prob']
                predictions.extend(y_probs.cpu().detach().numpy())
                true_labels.extend(labels.cpu().numpy())  # True labels
                video_ids.extend(data['video_id']) 
    # Group predictions and labels by video ID
    video_predictions = defaultdict(list)
    video_true_labels = defaultdict(list)
    for vid, pred, label in zip(video_ids, predictions, true_labels):
        video_predictions[vid].append(pred)
        video_true_labels[vid].append(label)
    # Aggregate predictions and true labels for each video
    video_predictions = {vid: np.mean(preds) for vid, preds in video_predictions.items()}
    video_true_labels = {vid: np.mean(labels) for vid, labels in video_true_labels.items()}  # Average labels
    # Convert aggregated values to arrays
    video_preds = np.array(list(video_predictions.values()))
    video_labels = np.array(list(video_true_labels.values()))
    return video_preds, video_labels

def calculate_metrics(true_labels,predictions,dataset,category,threshold_free=False):

    auc_roc = roc_auc_score(true_labels, predictions) # auc-roc
    ap = average_precision_score(true_labels, predictions)# average precision
    eer = EER(true_labels, predictions)
    if threshold_free:
        # Scores are not calibrated to a 0.5 threshold (e.g. STALL), so the threshold metrics are left empty
        print(f"{dataset} - AUC-ROC: {auc_roc:.3f}, EER: {eer:.3f}, AP {ap:.3f}")
        return {
            "Dataset": dataset,
            "Test Category": category,
            "AUC-ROC": auc_roc,
            "Fake Accuracy": None,
            "Real Accuracy": None,
            "Accuracy": None,
            "F1 Score": None,
            "EER": eer,
            "AP": ap,
            "Precision": None
        }
    pred_labels = (predictions > 0.5).astype(int)
    acc = accuracy_score(true_labels, pred_labels) # accuracy
    f1 = f1_score(true_labels, pred_labels) # f1 score
    precision = precision_score(true_labels, pred_labels) # precision
    # Compute class-wise accuracy
    fake_mask = (true_labels == 1)
    real_mask = (true_labels == 0)
    fake_acc = accuracy_score(true_labels[fake_mask], pred_labels[fake_mask]) if fake_mask.any() else None # fake video accuracy
    real_acc = accuracy_score(true_labels[real_mask], pred_labels[real_mask]) if real_mask.any() else None # real video accuracy
    print(f"{dataset} - AUC-ROC: {auc_roc:.3f}, Fake Acc: {fake_acc:.3f}, Real Acc: {real_acc:.3f}, Acc: {acc:.3f}, F1 Score: {f1:.3f}, EER: {eer:.3f}, AP {ap:.3f}, Precision: {precision:.3f}")
    return {
        "Dataset": dataset,
        "Test Category": category,
        "AUC-ROC": auc_roc,
        "Fake Accuracy": fake_acc,
        "Real Accuracy": real_acc,
        "Accuracy": acc,
        "F1 Score": f1,
        "EER": eer,
        "AP": ap,
        "Precision": precision 
    }

def main(args):
    
    # parse options and load config
    with open(args.detector_config, 'r') as f:
        config = yaml.safe_load(f)
    config = config.copy()
    # Optional Clip_VPT overrides
    if args.vpt_type is not None:
        config['model']['type'] = args.vpt_type
    if args.num_layers is not None:
        config['backbone']['num_layers'] = args.num_layers
    if args.prompt_length is not None:
        config['backbone']['prompt_length'] = args.prompt_length
    config['ckpt_test'] = args.ckpt_weights
    # init seed
    init_seed(config)
    # prepare the model (detector)
    model = load_model_from_config(config)
    model = load_checkpoint(config = config, model = model, base_dir = args.base_dir, ckpt_dir = args.ckpt_dir)
    # Define perturbation 
    perturbation_fn = None
    perturbation_param = None
    
    if args.perturbation_type!="None" and args.perturbation_level>0:
        perturbation_param = get_pert_parameter(args.perturbation_type, args.perturbation_level)
        perturbation_fn = get_pert_function(args.perturbation_type,perturbation_param)
    

    if args.cross_dataset=="GenVideo":
        #Test on genvideo dataset
        dataset_name = "GenVideo"
        all_datasets = ["MorphStudio", "Gen2", "HotShot","Lavie", "Show_1","MoonValley","Crafter", "ModelScope", "WildScrape"]

    elif args.cross_dataset=="Vahdati":
        dataset_name = "Vahdati"
        all_datasets = ["CogVideo", "Luma", "Pika","SVD", "VC","VC2"]

    elif args.cross_dataset=="GenVidBench":
        dataset_name = "GenVidBench"
        all_datasets = datasets = ["Pika", "VideoCrafter2", "Modelscope", "T2V-Zero", "MuseV", "SVD", "CogVideo", "Mora"]
    else:
        dataset_name = "Dataset"
        all_datasets =["HunyuanVideo", "Open-Sora", "EasyAnimate_I2V", "EasyAnimate_T2V","DynamiCrafter", "SVD","CogVideo_T2V","CogVideo_I2V", "Wan2.1", "Luma", "Gen3",
        "Veo3-T2V", "Veo3-I2V","Sora2-T2V", "Sora2-I2V"]
    results = []
    if args.dataset == "all":
        datasets = all_datasets
    else:
        datasets = [args.dataset]

    #Make Predictions for real videos
    test_loader_real = get_dataloaders_testing(base_dir=os.path.join(args.base_dir,dataset_name), dataset = "Real", category = args.category,
                                                frames_sampled = args.frames_sampled, config = config,
                                                perturbed = args.perturbed, perturbation_fn = perturbation_fn, perturbation_param = perturbation_param,
                                                cross_dataset = args.cross_dataset)
    predictions_real,true_labels_real = get_predictions(args, model, test_loader_real)

    model_name = get_model_name(config)

    if args.perturbed == 0:
        save_dir = os.path.join(args.base_dir, "classification", "results", model_name, "normal")
    else:
        save_dir = os.path.join(args.base_dir, "classification", "results", model_name, "pert")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(os.path.join(save_dir,"predictions"), exist_ok=True)
    # Make Predictions for fake videos
    for dataset in datasets:
        # Get data loaders
  
        test_loader_fake = get_dataloaders_testing(base_dir= os.path.join(args.base_dir,dataset_name), dataset = dataset, category = args.category,
                                                frames_sampled = args.frames_sampled, config = config,
                                                perturbed = args.perturbed, perturbation_fn = perturbation_fn, perturbation_param = perturbation_param,
                                                cross_dataset = args.cross_dataset)
        predictions_fake,true_labels_fake = get_predictions(args, model, test_loader_fake)
        result = calculate_metrics(np.concatenate([true_labels_real,true_labels_fake]),
                                    np.concatenate([predictions_real,predictions_fake]),
                                    dataset,args.category,
                                    threshold_free = config['model'].get('threshold_free', False))
        df_predictions = pd.DataFrame({
        "True Label": np.concatenate([true_labels_real, true_labels_fake]),
        "Predicted Probability": np.concatenate([predictions_real, predictions_fake])
        })
        predictions_output_path = os.path.join(save_dir,"predictions",f"{args.ckpt_dir.split('/')[0]}_{args.ckpt_dir.split('/')[1]}_{dataset}.csv")
        df_predictions.to_csv(predictions_output_path, index=False)    
        results.append(result)
    # Save DataFrame to CSV
    save_results(results = results, save_dir = save_dir, ckpt_dir = args.ckpt_dir, category = args.category,  perturbation_type = args.perturbation_type,
                 perturbation_level = args.perturbation_level, cross_dataset = args.cross_dataset)


if __name__ == '__main__':

    p = argparse.ArgumentParser(description="Testing of Classifier.")
    p.add_argument("--base_dir", type=str, default="/sotossta/DecepTIV", help="The base directory")
    p.add_argument('--dataset', type=str,choices= ["CogVideo_T2V", "CogVideo_I2V","Open-Sora","SVD","HunyuanVideo",
                                                   "EasyAnimate_T2V","EasyAnimate_I2V","DynamiCrafter", "Luma",
                                                   "Gen3","Wan2.1","Veo3-T2V", "Veo3-I2V", "Sora2-T2V", "Sora2-I2V", "all"])
    p.add_argument("--category", type=str, choices=["Firefighter", "Weather", "Soldier", "all"], default="Firefighter",
                   help="Category of dataset")
    p.add_argument('--perturbed', type=int,choices= [0,1],default=0)  
    p.add_argument("--frames_sampled",type=int,default=1) 
    p.add_argument('--detector_config', type=str,
                    default='/sotossta/DecepTIV/classification/configs/detectors/efficientnetb4.yaml',
                    help='path to detector YAML file')
    p.add_argument('--ckpt_dir', type=str,required=True,help='The directory to model weights')
    p.add_argument('--ckpt_weights', type=str,required=True,help='The name of model weights file')
    p.add_argument('--perturbation_type', type=str,default = "None",help='Type of the perturbation to apply on the go during testing')
    p.add_argument('--perturbation_level', type=int,choices = [0,1,2,3,4,5],help='Level of the perturbation to apply on the go during testing')
    p.add_argument('--cross_dataset', type=str, choices = ["GenVideo","Vahdati", "GenVidBench", "None"], default ="None" ,help='Test trained detector on GenVideo dataset')
    p.add_argument('--vpt_type', type=str, choices=["shallow", "deep"], default=None, help='Clip_VPT only: override model.type from the config')
    p.add_argument('--num_layers', type=int, default=None, help='Clip_VPT only: override backbone.num_layers from the config')
    p.add_argument('--prompt_length', type=int, default=None, help='Clip_VPT only: override backbone.prompt_length from the config')
    args = p.parse_args()
    # VC, DF and FRC act on whole videos and cannot be applied frame by frame
    if args.perturbation_type in {"VC", "DF", "FRC"}:
        p.error(f"--perturbation_type {args.perturbation_type} works on whole videos and "
                "cannot be applied frame by frame. Test on the pre-computed perturbed "
                "videos instead with --perturbed 1.")
    print(args)
    main(args)