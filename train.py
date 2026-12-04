from helper import *
from nets import *
from dataset import *

import os
from torch.utils.data import DataLoader
import torch.optim as optim
from collections import Counter

lg = get_logger(args)

net = InfC(args).cuda()
net.float()

train_data, query_data, retrieval_data, true_label = generate_dataset(
    captionFile=os.path.join(args.dp, args.dn, 'caption.mat'),
    indexFile=os.path.join(args.dp, args.dn, 'index.mat'),
    labelFile=os.path.join(args.dp, args.dn, 'label.mat'),
    maxWords=32,
    imageResolution=224,
    seed=args.sd,
    pt=args.pt,
    pr=args.pr,
    query_num=args.qn,
    train_num=args.tn
)

train_loader = DataLoader(
    dataset=train_data,
    batch_size=args.bs,
    shuffle=True,
    num_workers=args.nw,
    pin_memory=False,
)
query_loader = DataLoader(
    dataset=query_data,
    batch_size=args.bs//2,
    shuffle=True,
    num_workers=args.nw,
    pin_memory=False,
)
retrieval_loader = DataLoader(
    dataset=retrieval_data,
    batch_size=args.bs//2,
    shuffle=True,
    num_workers=args.nw,
    pin_memory=True,
)

train_labels = train_data.get_all_label().float()
lab_sum = train_labels.sum(dim=1)
mdcy = [multi_mapping(torch.tensor(c)) for c in range(args.nc + 1)]
img_L = train_labels
txt_L = train_labels
fus_L = train_labels
query_labels = query_data.get_all_label().float()
retrieval_labels = retrieval_data.get_all_label().float()
args.rn = len(retrieval_labels)

opt = BertAdam(
    [
        {'params': net.clip.parameters(), 'lr': args.clr},
        {'params': net.hash.img_hash.parameters(), 'lr': args.hlr},
        {'params': net.hash.img_cls.parameters(), 'lr': args.hlr},
        {'params': net.hash.txt_hash.parameters(), 'lr': args.hlr},
        {'params': net.hash.txt_cls.parameters(), 'lr': args.hlr},
    ],
    lr=args.hlr,
    warmup=0.05, schedule='warmup_cosine',
    b1=0.9, b2=0.98, e=1e-6, weight_decay=args.wd,
    max_grad_norm=1.0, t_total=args.ep*len(train_loader)
)

he_gcn = HeGCN(args.nb, args.nb).cuda()
bq_loss = nn.MSELoss()#BCEQuantization(0.5)

maps = [0, 0, 0, 0]
mapping = mapping_func()
cls_thresholds = torch.ones(args.nc).cuda() * args.tau
N = args.tn
dis_status = [-1] * N
dis_cnt = [0] * args.nc

def get_code(data_loader, length: int):
    img_buffer = torch.empty(length, args.nb, dtype=torch.float).cuda()
    text_buffer = torch.empty(length, args.nb, dtype=torch.float).cuda()

    with torch.no_grad():
        for image, text, key_padding_mask, label, index in data_loader:
            image = image.cuda()
            text = text.cuda()
            key_padding_mask = key_padding_mask.cuda()
            index = index.numpy()
            output_dict = net(image, text, key_padding_mask)

            img_hb = output_dict['img_hf'].detach()
            txt_hb = output_dict['txt_hf'].detach()

            img_buffer[index, :] = torch.sign(img_hb)
            text_buffer[index, :] = torch.sign(txt_hb)

        return img_buffer, text_buffer

def valid(epoch, map_t):
    global maps
    net.eval()

    q_i, q_t = get_code(query_loader, args.qn)
    r_i, r_t = get_code(retrieval_loader, args.rn)

    _k_ = None
    mAPi2t = calc_map_k(q_i.cuda(), r_t.cuda(), query_labels.cuda(), retrieval_labels.cuda(), _k_).item()
    mAPt2i = calc_map_k(q_t.cuda(), r_i.cuda(), query_labels.cuda(), retrieval_labels.cuda(), _k_).item()
    mAPi2i = calc_map_k(q_i.cuda(), r_i.cuda(), query_labels.cuda(), retrieval_labels.cuda(), _k_).item()
    mAPt2t = calc_map_k(q_t.cuda(), r_t.cuda(), query_labels.cuda(), retrieval_labels.cuda(), _k_).item()
    maps = [mAPi2t, mAPt2i, mAPi2i, mAPt2t]
    map_t.add_row([epoch+1, mAPi2t, mAPt2i, mAPi2i, mAPt2t])

    if epoch == args.ep - 1:
        q_i = q_i.cpu().detach().numpy()
        q_t = q_t.cpu().detach().numpy()
        r_i = r_i.cpu().detach().numpy()
        r_t = r_t.cpu().detach().numpy()
        q_l = query_labels.numpy()
        r_l = retrieval_labels.numpy()
        res_dict = {
            'q_img': q_i,
            'q_txt': q_t,
            'r_img': r_i,
            'r_txt': r_t,
            'q_l': q_l,
            'r_l': r_l
        }
        scio.savemat(os.path.join(args.sp, args.lg + args.dn + "_" + str(args.nb) + "_" + str(args.pr) + "_code.mat"), res_dict)
def train_epoch(epoch, loss_t):
    global maps
    loss_ = {
        'all': 0, 'sc': 0, 'qa': 0, 'cy': 0, 'g': 0, 'd': 0
    }

    for i, (img, txt, kpm, label, ind) in enumerate(train_loader):
        img, txt, kpm, label = img.float().cuda(), txt.cuda(), kpm.cuda(), label.float().cuda()
        iL, tL = img_L[ind].cuda(), txt_L[ind].cuda()
        iL, tL = ToPL(iL, label), ToPL(tL, label)
        
        out_dic = net(img, txt, kpm)
        img_hf, txt_hf = out_dic['img_hf'], out_dic['txt_hf']
        img_cls, txt_cls = out_dic['img_cls'], out_dic['txt_cls']
        
        fus_hf = (args.alpha * img_hf + (1-args.alpha) * txt_hf)
        heg = (label @ label.T == 0).float()
        heg = (1 - args.p) * (heg / torch.sum(heg + 1e-6, dim=1, keepdim=True))
        heg.fill_diagonal_(args.p)
        isg = (iL @ tL.T).float()
        isg = isg - isg * torch.eye(ind.shape[0]).cuda()
        isg = (1 - args.p) * (isg / torch.sum(isg + 1e-6, dim=1, keepdim=True))
        isg.fill_diagonal_(args.p)

        isg_hf, heg_hf = he_gcn(isg, heg, fus_hf)
        g_fhf = (isg_hf * args.gamma + heg_hf * (1-args.gamma))
        
        img_L[ind], txt_L[ind] = img_cls.detach().cpu(), txt_cls.detach().cpu()
        num_undis = dis_status.count(-1)
        if num_undis != N:
            max_counter = max(dis_cnt[c] for c in range(args.nc))
            if max_counter < num_undis:
                sum_counter = sum(dis_cnt[c] for c in range(args.nc))
                denominator = max(max_counter, N - sum_counter)
            else:
                denominator = max_counter
            for c in range(args.nc):
                beta = dis_cnt[c] / denominator
                cls_thresholds[c] = mapping(beta) * args.tau
        for b in range(ind.shape[0]):
            if dis_status[ind[b]] != -1:
                for c in dis_status[ind[b]]:
                    dis_cnt[c] -= 1
            dis_status[ind[b]] = -1
            tot = int(lab_sum[ind[b]])
            for c in range(args.nc):
                if iL[b][c] > 0 and (iL[b][c] < cls_thresholds[c] * mdcy[tot] or tL[b][c] < cls_thresholds[c] * mdcy[tot]):
                    if dis_status[ind[b]] == -1:
                        dis_status[ind[b]] = [c]
                    else:
                        dis_status[ind[b]].append(c)
                    dis_cnt[c] += 1
        
        loss_cy = mce_loss(img_cls, tL) + mce_loss(txt_cls, iL)
        sim = calculate_similarity(iL, tL, cls_thresholds)
        loss_d = bq_loss(g_fhf, img_hf) + bq_loss(g_fhf, txt_hf)
        loss_sc = similarity_loss(img_hf, txt_hf, sim) + similarity_loss(txt_hf, img_hf, sim)
        B = torch.sign(img_hf*args.alpha + txt_hf*(1-args.alpha))
        loss_qa = bq_loss(img_hf, B) + bq_loss(txt_hf, B)
        loss = loss_sc + loss_qa + loss_cy + loss_d
        opt.zero_grad()
        loss.backward()
        opt.step()

        loss_e = {
            'all': loss.item(), 'sc': loss_sc.item(), 'qa': loss_qa.item(), 'cy': loss_cy.item(), 'g': loss_g.item(), 'd': loss_d.item()
        }
        for key in loss_:
            loss_[key] += loss_e[key]

        if i % 20 == 0 or i == len(train_loader)-1:
            loss_str = str(
                {key: f"{value/(i+1):.3f}" for key, value in loss_.items()}
            )
            progress_bar(i, len(train_loader), loss_str + f" mAP: {maps[0]:.4f}(i2t) {maps[1]:.4f}(t2i) {maps[2]:.4f}(i2i) {maps[3]:.4f}(t2t) | {epoch+1}")
    loss_t.add_row([epoch+1]+list(loss_.values()))
    #lg.info(loss_str + f" mAP: {maps[0]:.4f}(i2t) {maps[1]:.4f}(t2i) {maps[2]:.4f}(i2i) {maps[3]:.4f}(t2t) | {epoch+1}")
def train():
    lg.info(">>> Start Train")
    net.train()
    loss_t = create_table(["Epoch", "All", "Sc", "Qa", "Cy", "G", "D"])
    map_t = create_table(["Epoch", "i2t", "t2i", "i2i", "t2t"])
    for ep in range(args.ep):            
        train_epoch(ep, loss_t)
        if (ep+1)%args.ve == 0:
            valid(ep, map_t)
    
    lg.info(">>> End Train")
    lg.info(f"{args.dn} {args.nb} {args.pt}_{args.pr}")
    
    info_t(lg, loss_t, 'Loss', '0.3')
    info_t(lg, map_t, 'MAP', '0.5')

    lg.info(">>> End Program")

if __name__ == '__main__':
    train()