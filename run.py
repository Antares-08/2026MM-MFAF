import collections
import json
import os
import time
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from utils.dataloader import *
from utils.Trainer import *
from model.MFAF import *


class Run():
    def __init__(self,config):
        self.dataset = config['dataset']
        self.mode = config['mode']
        self.epoches = config['epoches']
        self.batch_size = config['batch_size']
        self.early_stop = config['early_stop']
        self.device = config['device']
        self.lr = config['lr']
        self.alpha = config['alpha']
        self.beta = config['beta']
        self.path_ckp=config['path_ckp']
        self.path_tb=config['path_tb']
        self.inference_ckp=config['inference_ckp']
        self.use_framework = config.get('use_framework', True)
        self.fw_use_balance = config.get('fw_use_balance', True)
        self.fw_use_ud = config.get('fw_use_ud', True)
        self.fw_use_uni = config.get('fw_use_uni', True)
        self.fusion_method = config.get('fusion_method', 'sum')
        self.router_temperature = config.get('router_temperature', 0.1)

    def get_dataloader(self,data_path):
        dataset=_Dataset(data_path,self.dataset)
        collate_fn=collate_fn_FakeingRecipe
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)
        return dataloader

    def main(self):
        # 将 fusion_method 和 router_temperature 传入模型，便于做融合方式与温度的消融
        self.model = _Model(self.dataset, fusion_method=self.fusion_method, temperature=self.router_temperature)
        
        if self.mode=='train':
            if self.dataset=='fakesv':
                data_split_dir=''
                save_predict_result_path=''
            elif self.dataset=='fakett':
                data_split_dir=''
                save_predict_result_path='./predict_result/FakeTT/'
            
            train_data_path=data_split_dir+''
            test_data_path=data_split_dir+''
            val_data_path=data_split_dir+''

            data_load_time_start = time.time()
            train_dataloader=self.get_dataloader(train_data_path)
            test_dataloader=self.get_dataloader(test_data_path)
            val_dataloader=self.get_dataloader(val_data_path)
            dataloaders=dict(zip(['train','test','val'],[train_dataloader,test_dataloader,val_dataloader]))
            print ('data load time: %.2f' % (time.time() - data_load_time_start))
            trainer=Trainer(model=self.model,
                            device=self.device,
                            lr=self.lr,
                            dataloaders=dataloaders,
                            epoches=self.epoches,
                            model_name='MFAF',
                            save_predict_result_path=save_predict_result_path,
                            beta_c=self.alpha,
                            beta_n=self.beta,
                            early_stop=self.early_stop,
                            save_param_path=self.path_ckp+self.dataset+"/",
                            writer=SummaryWriter(self.path_tb+self.dataset+"/"),
                            use_framework=self.use_framework,
                            use_framework_balance=self.fw_use_balance,
                            use_framework_ud=self.fw_use_ud,
                            use_framework_uni=self.fw_use_uni)
            ckp_path=trainer.train()
            result=trainer.test(ckp_path)
        elif self.mode=='inference_test':
            if self.dataset=='fakesv':
                test_file=''
                save_predict_result_path='./predict_result/FakeSV/'
            elif self.dataset=='fakett':
                test_file='.'
                save_predict_result_path='./predict_result/FakeTT/'
            dataloader=self.get_dataloader(test_file)
            inferncer=Inferencer(model=self.model,device=self.device,model_name='MFAF',dataset=self.dataset,dataloader=dataloader,save_predict_result_path=save_predict_result_path,use_framework=self.use_framework)
            result=inferncer.inference(self.inference_ckp)
