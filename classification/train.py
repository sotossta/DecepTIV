import argparse
import os
import yaml
from utils import load_model_from_config, choose_optimizer, init_seed
from trainer.trainer import Trainer
from prepare_data import get_dataloaders

def main(args):

    # parse options and load config
    with open(args.detector_config, 'r') as f:
        config = yaml.safe_load(f)
    # Optional Clip_VPT overrides
    if args.vpt_type is not None:
        config['model']['type'] = args.vpt_type
    if args.num_layers is not None:
        config['backbone']['num_layers'] = args.num_layers
    # init seed
    init_seed(config)
    # prepare the model (detector)
    model = load_model_from_config(config)
    # prepare the optimizer
    print(f"Learning Rate: {config['optimizer'][config['optimizer']['type']]['lr']}")
    optimizer = choose_optimizer(model, config)
    #-------------------- Define dataloaders -------------------
    train_loader, val_loader= get_dataloaders(base_dir=os.path.join(args.base_dir,"Dataset"), dataset=args.dataset, category=args.category,
                                             frames_sampled=args.frames_sampled_real, balanced = args.balanced, config=config)
    # prepare the metric
    config = config.copy()  # create a copy of config to avoid altering the original one
    config['save_dir'] = os.path.join(args.base_dir,"classification/ckpts")  # specify save_dir for model
    # prepare the trainer
    trainer = Trainer(config, model, optimizer, dataset=args.dataset,category = args.category,balanced=args.balanced)
    # start training
    for epoch in range(config['start_epoch'], config['nEpochs']):

        print(f"Training epoch: {epoch}")
        trainer.model.epoch = epoch
        trainer.train_epoch(
                    epoch=epoch,
                    train_loader=train_loader,
                    val_loader=val_loader,
                )

if __name__ == '__main__':

    p = argparse.ArgumentParser(description="Training of Classifier.")
    p.add_argument("--base_dir", type=str, default="/sotossta/DecepTIV", help="The base directory")
    p.add_argument('--dataset', type=str,choices= ["HunyuanVideo","Open-Sora","EasyAnimate_I2V",
                                                    "EasyAnimate_T2V","DynamiCrafter", "SVD","all"])
    p.add_argument("--category", type=str, choices=["Firefighter", "Weather", "Soldier", "all"], default="Firefighter",
                   help="Category of dataset")
    p.add_argument("--frames_sampled_real",type=int,default=1) 
    p.add_argument("--balanced",type=int,default=1) 
    p.add_argument('--detector_config', type=str,
                    default='/sotossta/DecepTIV/classification/configs/detectors/efficientnetb4.yaml',
                    help='path to detector YAML file')
    p.add_argument('--vpt_type', type=str, choices=["shallow", "deep"], default=None, help='Clip_VPT only: override model.type from the config')
    p.add_argument('--num_layers', type=int, default=None, help='Clip_VPT only: override backbone.num_layers from the config')
    args = p.parse_args()
    print(args)
    main(args)

    



   