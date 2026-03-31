import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import tqdm
from sklearn.metrics import *
from tqdm import tqdm
from utils.metrics import *
import copy


class Trainer():
    def __init__(self,model,device,lr,dataloaders,save_param_path,writer,early_stop,epoches,model_name,save_predict_result_path,beta_c,beta_n,scheduler_option=False,save_threshold = 0.7, start_epoch = 0, use_framework: bool = False, use_framework_balance: bool = True, use_framework_ud: bool = True, use_framework_uni: bool = True, beta_ib: float = 8e-4):
        self.model = model
        self.device = device
        self.model_name = model_name
        self.dataloaders = dataloaders
        self.start_epoch = start_epoch
        self.num_epochs = epoches
        self.early_stop = early_stop
        self.save_threshold = save_threshold
        self.writer = writer
        self.scheduler_option=scheduler_option
        self.beta_c=beta_c
        self.beta_n=beta_n
        # 信息瓶颈中 CE 项的系数 β
        self.beta_ib = beta_ib
        # 是否启用 framework.md 中的 EMOE 框架训练
        self.use_framework = use_framework
        # 更细粒度的 framework 消融开关
        self.use_framework_balance = use_framework_balance
        self.use_framework_ud = use_framework_ud
        self.use_framework_uni = use_framework_uni
        if os.path.exists(save_param_path):
            self.save_param_path = save_param_path
        else:
            self.save_param_path = os.makedirs(save_param_path)
            self.save_param_path= save_param_path

        if os.path.exists(save_predict_result_path):
            self.save_predict_result_path = save_predict_result_path
        else:
            self.save_predict_result_path = os.makedirs(save_predict_result_path)
            self.save_predict_result_path= save_predict_result_path

        self.lr = lr

        self.CEloss = nn.CrossEntropyLoss()

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=5e-5)  
        if scheduler_option:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    self.optimizer,
                    mode='min',
                    patience=1,
                    min_lr=1e-6,
                    verbose=True)
            
            
    def train(self):
        since = time.time()

        self.model.cuda()

        best_model_wts_test = copy.deepcopy(self.model.state_dict())
        best_f1_test = 0.0
        best_epoch_test = 0
        is_earlystop = False

        for epoch in range(self.start_epoch, self.start_epoch+self.num_epochs):
            if is_earlystop:
                break
            print('-' * 50)
            print('Epoch {}/{}'.format(epoch, self.start_epoch+self.num_epochs - 1))
            print('-' * 50)

            #train phase
            self.model.train()
            print('-' * 10)
            print ('TRAIN')
            print('-' * 10)
            running_loss = 0.0 
            tpred = []
            tlabel = []


            for batch in tqdm(self.dataloaders['train']):
                self.optimizer.zero_grad()
                batch_data=batch
                for k,v in batch_data.items():
                    if k!='vid':
                        batch_data[k]=v.cuda()
                labels = batch_data['label']

                if self.use_framework:
                    # ===== 按 framework.md 构造三部分损失 + 信息瓶颈降噪损失 =====
                    fw_out = self.model(use_framework=True, **batch_data)
                    logits_c = fw_out['logits_c']
                    logits_l = fw_out['logits_l']
                    logits_v = fw_out['logits_v']
                    logits_a = fw_out['logits_a']
                    logits_e = fw_out.get('logits_e', None)
                    router_w = fw_out['router_weight']

                    # 主任务损失 L_task = L_multi + L_uni
                    loss_multi = self.CEloss(logits_c, labels)
                    loss_l = self.CEloss(logits_l, labels)
                    loss_v = self.CEloss(logits_v, labels)
                    loss_a = self.CEloss(logits_a, labels)
                    if logits_e is not None:
                        loss_e = self.CEloss(logits_e, labels)
                        if self.use_framework_uni:
                            loss_uni = (loss_l + loss_v + loss_a + loss_e) / 4.0  # 修改：从/3.0改为/4.0
                        else:
                            loss_uni = 0.0
                    else:
                        if self.use_framework_uni:
                            loss_uni = (loss_l + loss_v + loss_a) / 3.0
                        else:
                            loss_uni = 0.0
                    loss_task = loss_multi + loss_uni

                    # 专家平衡损失 L_balance
                    # 使用逐样本 CE 作为误差 c_m，构造重要性分布 I，与路由权重 W 对齐
                    eps = 1e-6
                    ce_l_sample = nn.functional.cross_entropy(logits_l, labels, reduction='none')
                    ce_v_sample = nn.functional.cross_entropy(logits_v, labels, reduction='none')
                    ce_a_sample = nn.functional.cross_entropy(logits_a, labels, reduction='none')
                    # c_m 越小表示该模态越重要
                    if logits_e is not None:
                        ce_e_sample = nn.functional.cross_entropy(logits_e, labels, reduction='none')
                        inv_err = torch.stack([
                            1.0 / (ce_l_sample + eps),
                            1.0 / (ce_v_sample + eps),
                            1.0 / (ce_a_sample + eps),
                            1.0 / (ce_e_sample + eps),  # 添加事件
                        ], dim=1)  # (B, 4)
                    else:
                        inv_err = torch.stack([
                            1.0 / (ce_l_sample + eps),
                            1.0 / (ce_v_sample + eps),
                            1.0 / (ce_a_sample + eps),
                        ], dim=1)  # (B, 3)
                    importance = torch.softmax(inv_err.detach(), dim=-1)  # I，梯度不回传

                    # 相似度损失：使用 MSE(W, I)
                    loss_sim = nn.functional.mse_loss(router_w, importance)

                    # 路由熵损失：鼓励权重分布不过于极端（最大化熵）
                    entropy = -torch.sum(router_w * torch.log(router_w + eps), dim=-1)  # (B,)
                    loss_entropy = -entropy.mean()  # 最小化 -H 等价于最大化熵

                    alpha = 0.1
                    loss_balance = loss_entropy + alpha * loss_sim

                    # 单模态蒸馏损失 L_ud
                    # 使用多模态 logits_c 与基于 W 加权的单模态 logits 之间的 MSE
                    if logits_e is not None:
                        z_uni = (
                            router_w[:, 0].unsqueeze(-1) * logits_l +
                            router_w[:, 1].unsqueeze(-1) * logits_v +
                            router_w[:, 2].unsqueeze(-1) * logits_a +
                            router_w[:, 3].unsqueeze(-1) * logits_e  # 添加事件
                        )
                    else:
                        z_uni = (
                            router_w[:, 0].unsqueeze(-1) * logits_l +
                            router_w[:, 1].unsqueeze(-1) * logits_v +
                            router_w[:, 2].unsqueeze(-1) * logits_a
                        )
                    loss_ud = nn.functional.mse_loss(fw_out['logits_c'], z_uni.detach())

                    # ===== 信息瓶颈损失 L_IB：对 Router 之前的 f_m 进行 KL + β * CE 约束 =====
                    ib_kl_l = fw_out.get('ib_kl_l', None)
                    ib_kl_v = fw_out.get('ib_kl_v', None)
                    ib_kl_a = fw_out.get('ib_kl_a', None)
                    ib_kl_e = fw_out.get('ib_kl_e', None)
                    ib_logits_l = fw_out.get('ib_logits_l', None)
                    ib_logits_v = fw_out.get('ib_logits_v', None)
                    ib_logits_a = fw_out.get('ib_logits_a', None)
                    ib_logits_e = fw_out.get('ib_logits_e', None)

                    if ib_kl_l is not None:
                        ce_ib_l = self.CEloss(ib_logits_l, labels)
                        ce_ib_v = self.CEloss(ib_logits_v, labels)
                        ce_ib_a = self.CEloss(ib_logits_a, labels)
                        ce_ib_e = self.CEloss(ib_logits_e, labels)

                        loss_ib = self.beta_ib *(
                            ib_kl_l + ib_kl_v + ib_kl_a + ib_kl_e) + (ce_ib_l + ce_ib_v + ce_ib_a + ce_ib_e)
                        
                    else:
                        loss_ib = 0.0

                    lambda1 = 0.1
                    lambda2 = 0.1
                    # 根据开关对各部分损失加权或屏蔽
                    if not self.use_framework_balance:
                        loss_balance = 0.0
                    if not self.use_framework_ud:
                        loss_ud = 0.0
                    loss = loss_task + lambda1 * loss_balance + lambda2 * loss_ud + 0.01* loss_ib

                    # 预测用于指标统计：使用多模态头 logits_c
                    outputs_for_metric = logits_c
                else:
                    outputs,output_content,output_narative = self.model(**batch_data)
                                    
                    loss=self.CEloss(outputs, labels)+self.beta_c*self.CEloss(output_content, labels)+self.beta_n*self.CEloss(output_narative, labels)
                    outputs_for_metric = outputs

                loss.backward()
                self.optimizer.step()

                
                running_loss += loss.item() * labels.size(0)
                tpred.extend(torch.max(outputs_for_metric, 1)[1].tolist())

                
                tlabel.extend(labels.tolist())

            epoch_loss = running_loss / len(self.dataloaders['train'].dataset)
            print('Train Loss: {:.4f} '.format(epoch_loss))
            results = metrics(tlabel, tpred)
            print (results)

            
            self.writer.add_scalar('Loss/train', epoch_loss, epoch)
            self.writer.add_scalar('Acc/train', results['acc'], epoch)
            self.writer.add_scalar('F1/train', results['f1'], epoch)
            
            #val phase
            self.model.eval()
            print('-' * 10)
            print ('VAL')
            print('-' * 10)
            val_loss = 0.0 
            val_tpred = []
            val_tlabel = [] 
            for batch in tqdm(self.dataloaders['val']):
                batch_data=batch
                for k,v in batch_data.items():
                    if k!='vid':
                        batch_data[k]=v.cuda()
                labels = batch_data['label']
                with torch.no_grad():
                    if self.use_framework:
                        fw_out = self.model(use_framework=True, **batch_data)
                        logits_c = fw_out['logits_c']
                        logits_l = fw_out['logits_l']
                        logits_v = fw_out['logits_v']
                        logits_a = fw_out['logits_a']
                        logits_e = fw_out.get('logits_e', None)  # 获取事件logits
                        router_w = fw_out['router_weight']

                        # 主任务损失 L_task = L_multi + L_uni
                        loss_multi = self.CEloss(logits_c, labels)
                        loss_l = self.CEloss(logits_l, labels)
                        loss_v = self.CEloss(logits_v, labels)
                        loss_a = self.CEloss(logits_a, labels)
                        if logits_e is not None:
                            loss_e = self.CEloss(logits_e, labels)
                            if self.use_framework_uni:
                                loss_uni = (loss_l + loss_v + loss_a + loss_e) / 4.0
                            else:
                                loss_uni = 0.0
                        else:
                            if self.use_framework_uni:
                                loss_uni = (loss_l + loss_v + loss_a) / 3.0
                            else:
                                loss_uni = 0.0
                        loss_task = loss_multi + loss_uni

                        # 专家平衡损失 L_balance
                        eps = 1e-6
                        ce_l_sample = nn.functional.cross_entropy(logits_l, labels, reduction='none')
                        ce_v_sample = nn.functional.cross_entropy(logits_v, labels, reduction='none')
                        ce_a_sample = nn.functional.cross_entropy(logits_a, labels, reduction='none')
                        if logits_e is not None:
                            ce_e_sample = nn.functional.cross_entropy(logits_e, labels, reduction='none')
                            inv_err = torch.stack([
                                1.0 / (ce_l_sample + eps),
                                1.0 / (ce_v_sample + eps),
                                1.0 / (ce_a_sample + eps),
                                1.0 / (ce_e_sample + eps),  # 添加事件
                            ], dim=1)  # (B, 4)
                        else:
                            inv_err = torch.stack([
                                1.0 / (ce_l_sample + eps),
                                1.0 / (ce_v_sample + eps),
                                1.0 / (ce_a_sample + eps),
                            ], dim=1)  # (B, 3)
                        importance = torch.softmax(inv_err.detach(), dim=-1)
                        loss_sim = nn.functional.mse_loss(router_w, importance)
                        entropy = -torch.sum(router_w * torch.log(router_w + eps), dim=-1)
                        loss_entropy = -entropy.mean()
                        alpha = 0.1
                        loss_balance = loss_entropy + alpha * loss_sim

                        # 单模态蒸馏损失 L_ud
                        if logits_e is not None:
                            z_uni = (
                                router_w[:, 0].unsqueeze(-1) * logits_l +
                                router_w[:, 1].unsqueeze(-1) * logits_v +
                                router_w[:, 2].unsqueeze(-1) * logits_a +
                                router_w[:, 3].unsqueeze(-1) * logits_e  # 添加事件
                            )
                        else:
                            z_uni = (
                                router_w[:, 0].unsqueeze(-1) * logits_l +
                                router_w[:, 1].unsqueeze(-1) * logits_v +
                                router_w[:, 2].unsqueeze(-1) * logits_a
                            )
                        loss_ud = nn.functional.mse_loss(fw_out['logits_c'], z_uni.detach())

                        # ===== 信息瓶颈验证损失（与训练阶段形式一致，用于统计） =====
                        ib_kl_l = fw_out.get('ib_kl_l', None)
                        ib_kl_v = fw_out.get('ib_kl_v', None)
                        ib_kl_a = fw_out.get('ib_kl_a', None)
                        ib_kl_e = fw_out.get('ib_kl_e', None)
                        ib_logits_l = fw_out.get('ib_logits_l', None)
                        ib_logits_v = fw_out.get('ib_logits_v', None)
                        ib_logits_a = fw_out.get('ib_logits_a', None)
                        ib_logits_e = fw_out.get('ib_logits_e', None)

                        if ib_kl_l is not None:
                            ce_ib_l = self.CEloss(ib_logits_l, labels)
                            ce_ib_v = self.CEloss(ib_logits_v, labels)
                            ce_ib_a = self.CEloss(ib_logits_a, labels)
                            ce_ib_e = self.CEloss(ib_logits_e, labels)

                            loss_ib = (
                                ib_kl_l + ib_kl_v + ib_kl_a + ib_kl_e
                                + self.beta_ib * (ce_ib_l + ce_ib_v + ce_ib_a + ce_ib_e)
                            )
                        else:
                            loss_ib = 0.0

                        lambda1 = 0.1
                        lambda2 = 0.1
                        if not self.use_framework_balance:
                            loss_balance = 0.0
                        if not self.use_framework_ud:
                            loss_ud = 0.0
                        loss = loss_task + lambda1 * loss_balance + lambda2 * loss_ud + loss_ib
                        outputs_for_metric = logits_c
                    else:
                        outputs,output_content,output_narative = self.model(**batch_data)
                        
                        loss=self.CEloss(outputs, labels)+self.beta_c*self.CEloss(output_content, labels)+self.beta_n*self.CEloss(output_narative, labels)
                        outputs_for_metric = outputs
                    
                val_loss += loss.item() * labels.size(0)
                val_tpred.extend(torch.max(outputs_for_metric, 1)[1].tolist())
               
                val_tlabel.extend(labels.tolist())
            epoch_loss_val = val_loss / len(self.dataloaders['test'].dataset)
            print('Val Loss: {:.4f} '.format(epoch_loss_val))
            results_val = metrics(val_tlabel, val_tpred)
            print (results_val)
            if self.scheduler_option:
                self.scheduler.step(epoch_loss_val)
            
            if results_val['f1']>best_f1_test:
                best_f1_test = results_val['f1']
                best_epoch_test = epoch
                best_model_wts_test = copy.deepcopy(self.model.state_dict())
                if best_f1_test > self.save_threshold:
                    torch.save(best_model_wts_test, self.save_param_path+self.model_name+"_val_" + str(best_epoch_test) + "_{0:.4f}".format(best_f1_test))
                    print("saved "+self.save_param_path+self.model_name+ "_val_" + str(best_epoch_test) + "_{0:.4f}".format(best_f1_test))
            else:
                if epoch - best_epoch_test >= self.early_stop-1:
                    is_earlystop = True
                    print("early stop at epoch "+str(epoch))

        time_elapsed = time.time() - since

        print('Training complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
        print("Best model on val: epoch" + str(best_epoch_test) + "_" + str(best_f1_test))
        ckp_path=self.save_param_path+self.model_name+"_val_" + str(best_epoch_test) + "_{0:.4f}".format(best_f1_test)

        return ckp_path

    def test(self,ckp_path):
        self.model.load_state_dict(torch.load(ckp_path))
        since=time.time()
        self.model.cuda()
        self.model.eval()
        pred = []
        label = []
        vid=[]

        for batch in tqdm(self.dataloaders['test']):
            with torch.no_grad(): 
                batch_data=batch
                for k,v in batch_data.items():
                    if k!='vid':
                        batch_data[k]=v.cuda()
                labels = batch_data['label']
                if self.use_framework:
                    fw_out = self.model(use_framework=True, **batch_data)
                    logits_c = fw_out['logits_c']
                    outputs_for_metric = logits_c
                else:
                    outputs,output_content,output_narative = self.model(**batch_data)
                    outputs_for_metric = outputs
                label.extend(labels.tolist())
                pred.extend(torch.max(outputs_for_metric, 1)[1].tolist())
               
                vid.extend(batch_data['vid'])
        time_elapsed = time.time() - since
        print('Testing complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
        
        result=pd.DataFrame({'vid':vid,'label':label,'pred':pred})
        result.to_csv(self.save_predict_result_path+self.model_name+'.csv',sep='\t',index=False)

        print (get_confusionmatrix_fnd(np.array(pred), np.array(label)))
        print (metrics(label, pred))
       
        return metrics(label, pred)


class Inferencer():
    def __init__(self,model,device,model_name,dataset,dataloader,save_predict_result_path,use_framework: bool = False):
        self.model = model
        self.device = device
        self.model_name = model_name
        self.dataset=dataset
        self.dataloader=dataloader
        if os.path.exists(save_predict_result_path):
            self.save_predict_result_path = save_predict_result_path
        else:
            self.save_predict_result_path = os.makedirs(save_predict_result_path)
            self.save_predict_result_path= save_predict_result_path
        self.use_framework = use_framework


    def inference(self,ckp_path):
        self.model.load_state_dict(torch.load(ckp_path), strict=False)
        since=time.time()
        self.model.cuda()
        self.model.eval()

        label=[]
        vid=[]
        pred=[]
        
        for batch in tqdm(self.dataloader):
            with torch.no_grad(): 
                batch_data=batch
                for k,v in batch_data.items():
                    if k!='vid':
                        batch_data[k]=v.cuda()
                labels = batch_data['label']
                if self.use_framework:
                    fw_out = self.model(use_framework=True, **batch_data)
                    logits_c = fw_out['logits_c']
                    outputs_for_metric = logits_c
                else:
                    outputs,output_content,output_narative = self.model(**batch_data)
                    outputs_for_metric = outputs
                label.extend(labels.tolist())
                pred.extend(torch.max(outputs_for_metric, 1)[1].tolist())
               
                vid.extend(batch_data['vid'])
        time_elapsed = time.time() - since
        print('Inference complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
        
        result=pd.DataFrame({'vid':vid,'label':label,'pred':pred})
        result.to_csv(self.save_predict_result_path+self.model_name+'.csv',sep='\t',index=False)

        print (get_confusionmatrix_fnd(np.array(pred), np.array(label)))
        print (metrics(label, pred))
       
        return metrics(label, pred)
