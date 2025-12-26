from transformers import BertConfig, BertModel, BertTokenizer, RobertaForMaskedLM, RobertaModel, RobertaConfig
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as cv_models
import math
from torch.nn.utils.rnn import pad_sequence
from config import DEVICE
from mymodel.gat import GraphAttentionLayer
from pre_model import RobertaEncoder
import copy

class Network(nn.Module):
    def __init__(self, configs):
        super(Network, self).__init__()
        self.fuse = FuseModel(configs)
        self.pred_e = Pre_Predictions(configs)

    def forward(self, query, query_mask,
                image_input, image_mask,
                query_seg, query_len, seq_len, doc_len, adj, q_type):

        text_image_output, query_h = self.fuse(query, query_mask,
                                               image_input, image_mask,
                                               query_seg, query_len,
                                               seq_len, doc_len, adj)
        doc_sents_h = torch.cat((query_h, text_image_output), dim=-1 )
        pred = self.pred_e(doc_sents_h)
        return pred

    def loss_pre(self, pred, true, mask):
        true = torch.FloatTensor(true.float()).to(DEVICE)
        mask = torch.BoolTensor(mask.bool()).to(DEVICE)
        pred = pred.masked_select(mask)
        true = true.masked_select(mask)
        criterion = nn.BCELoss()
        loss = criterion(pred, true)
        return loss


class TextModel(nn.Module):
    def __init__(self, configs):
        super(TextModel, self).__init__()
        hidden_size = configs.feat_dim
        self.bert = BertModel.from_pretrained(configs.bert_cache_path)
        self.config = BertConfig.from_pretrained(configs.bert_cache_path)
        self.tokenizer = BertTokenizer.from_pretrained(configs.bert_cache_path)

    def get_config(self):
        return self.config

    def forward(self, query, query_mask, query_seg, query_len, seq_len, doc_len):
        hidden_states = self.bert(
            input_ids=query.to(DEVICE),
            attention_mask=query_mask.to(DEVICE),
            token_type_ids=query_seg.to(DEVICE)
        )[0]
        return hidden_states


class ClauseEncoder(nn.Module):
    def __init__(self, configs):
        super(ClauseEncoder, self).__init__()
        self.fc_query = nn.Linear(768, 1)

    def forward(self, hidden_states, query_len, seq_len, doc_len):
        hidden_states, mask_doc, query_state, mask_query = \
            self.get_sentence_state(hidden_states, query_len, seq_len, doc_len)

        alpha_q = self.fc_query(query_state).squeeze(-1)
        mask_query = 1 - mask_query
        alpha_q = alpha_q.to(torch.float32)
        alpha_q.data.masked_fill_(mask_query.bool(), -9e5)
        alpha_q = F.softmax(alpha_q, dim=-1).unsqueeze(-1).repeat(1, 1, query_state.size(-1))

        query_state = torch.sum(alpha_q * query_state, dim=1)
        query_state = query_state.unsqueeze(1).repeat(1, hidden_states.size(1), 1)
        return hidden_states.to(DEVICE), mask_doc.to(DEVICE), query_state.to(DEVICE)

    def get_sentence_state(self, hidden_states, query_lens, seq_lens, doc_len):
        sentence_state_all = []
        query_state_all = []
        mask_all = []
        mask_query = []
        max_seq_len = 0
        for seq_len in seq_lens:
            for l in seq_len:
                max_seq_len = max(max_seq_len, l)
        max_doc_len = max(doc_len)
        max_query_len = max(query_lens)

        for i in range(hidden_states.size(0)):
            # query
            query = hidden_states[i, 1 : query_lens[i] + 1]
            assert query.size(0) == query_lens[i]
            if query_lens[i] < max_query_len:
                query = torch.cat([
                    query,
                    torch.zeros((max_query_len - query_lens[i], query.size(1))).to(DEVICE)
                ], dim=0)
            query_state_all.append(query.unsqueeze(0))
            mask_query.append([1]*query_lens[i] + [0]*(max_query_len - query_lens[i]))

            # doc sents
            mask = []
            begin = query_lens[i] + 2
            sentence_state = []
            for s_len in seq_lens[i]:
                sentence = hidden_states[i, begin : begin + s_len]
                begin += s_len
                if sentence.size(0) < max_seq_len:
                    sentence = torch.cat([
                        sentence,
                        torch.zeros((max_seq_len - s_len, sentence.size(-1))).to(DEVICE)
                    ], dim=0)
                sentence_state.append(sentence.unsqueeze(0))
                mask.append([1]*s_len + [0]*(max_seq_len - s_len))
            sentence_state = torch.cat(sentence_state, dim=0).to(DEVICE)
            if sentence_state.size(0) < max_doc_len:
                padding_num = max_doc_len - sentence_state.size(0)
                mask.extend([[0]*max_seq_len]*padding_num)
                padding = torch.zeros(
                    (padding_num, sentence_state.size(-2), sentence_state.size(-1))
                ).to(DEVICE)
                sentence_state = torch.cat([sentence_state, padding], dim=0)

            sentence_state_all.append(sentence_state.unsqueeze(0))
            mask_all.append(mask)

        query_state_all = torch.cat(query_state_all, dim=0).to(DEVICE)
        mask_query = torch.tensor(mask_query).to(DEVICE)
        sentence_state_all = torch.cat(sentence_state_all, dim=0).to(DEVICE)
        mask_all = torch.tensor(mask_all).to(DEVICE)
        return sentence_state_all, mask_all, query_state_all, mask_query


class GraphNN(nn.Module):
    def __init__(self, configs):
        super(GraphNN, self).__init__()
        in_dim = configs.feat_dim
        self.gnn_dims = [in_dim] + [int(dim) for dim in configs.gnn_dims.strip().split(',')]
        self.gnn_layers = len(self.gnn_dims) - 1
        self.att_heads = [int(att_head) for att_head in configs.att_heads.strip().split(',')]
        self.gnn_layer_stack = nn.ModuleList()
        for i in range(self.gnn_layers):
            input_dim_i = self.gnn_dims[i] if i == 0 else self.gnn_dims[i]*self.att_heads[i-1]
            self.gnn_layer_stack.append(
                GraphAttentionLayer(self.att_heads[i], input_dim_i, self.gnn_dims[i+1], configs.dp)
            )

    def forward(self, doc_sents_h, doc_len, adj):
        for i, gnn_layer in enumerate(self.gnn_layer_stack):
            doc_sents_h = gnn_layer(doc_sents_h, adj)
        return doc_sents_h

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1   = nn.Conv2d(in_planes, in_planes // 16, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2   = nn.Conv2d(in_planes // 16, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return x * self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv1(out)
        return x * self.sigmoid(out)

class ImageModel(nn.Module):
    def __init__(self, configs):
        super(ImageModel, self).__init__()
        if configs.image_model == 'resnet-152':
            self.resnet = cv_models.resnet152(pretrained=True)
        elif configs.image_model == 'resnet-101':
            self.resnet = cv_models.resnet101(pretrained=True)
        elif configs.image_model == 'resnet-50':
            self.resnet = cv_models.resnet50(pretrained=True)
        elif configs.image_model == 'resnet-34':
            self.resnet = cv_models.resnet34(pretrained=True)
        elif configs.image_model == 'resnet-18':
            self.resnet = cv_models.resnet18(pretrained=True)

        self.resnet_encoder = nn.Sequential(*(list(self.resnet.children())[:-2]))
        self.resnet_avgpool = nn.Sequential(list(self.resnet.children())[-2])
        self.output_dim = self.resnet_encoder[7][2].conv3.out_channels

        self.CA = ChannelAttention(self.output_dim)
        self.SA = SpatialAttention()
        # 融合权重计算网络 (使用全连接层)
        self.fc = nn.Sequential(
            nn.Linear(2048, 1024),  
            ActivateFun(configs),
            nn.Linear(1024, 512), 
            ActivateFun(configs),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )

        for param in self.resnet.parameters():
            if configs.fixed_image_model:
                param.requires_grad = False
            else:
                param.requires_grad = True

    def get_output_dim(self):
        return self.output_dim

    def forward(self, images):
        image_encoder = self.resnet_encoder(images)
        image_cls = self.resnet_avgpool(image_encoder)
        image_cls = torch.flatten(image_cls, 1)
        image_encoder_CA = self.CA(image_encoder)
        image_encoder_SA = self.SA(image_encoder_CA)
        image_cls_SA = self.resnet_avgpool(image_encoder_SA)
        image_cls_SA = torch.flatten(image_cls_SA, 1)
        fusion_weight = self.fc(image_cls_SA)
        image_cls_fused = image_cls + fusion_weight * image_cls_SA
        return image_encoder, image_cls, image_cls_fused


class FuseModel(nn.Module):
    def __init__(self, configs):
        super(FuseModel, self).__init__()
        self.fuse_type = configs.fuse_type
        self.image_output_type = configs.image_output_type
        self.weight1 = configs.weight1
        self.weight2 = configs.weight2

        self.text_model = TextModel(configs)
        self.ClauseAtten = ClauseEncoder(configs)
        self.gnn = GraphNN(configs)
        self.image_model = ImageModel(configs)
        self.image_text_cross = CrossAttention(768, 768, 192, 192, 4)

        self.text_config = copy.deepcopy(self.text_model.get_config())
        self.image_config = copy.deepcopy(self.text_model.get_config())

        self.text_config.num_attention_heads = configs.tran_dim // 64
        self.text_config.hidden_size = configs.tran_dim
        self.text_config.num_hidden_layers = configs.tran_num_layers

        self.image_config.num_attention_heads = configs.tran_dim // 64
        self.image_config.hidden_size = configs.tran_dim
        self.image_config.num_hidden_layers = configs.image_num_layers
        if self.text_config.is_decoder:
            self.use_cache = self.text_config.use_cache
        else:
            self.use_cache = False

        self.text_image_encoder = RobertaEncoder(self.text_config)
        self.image_encoder = RobertaEncoder(self.image_config)

        self.text_change = nn.Sequential(
            nn.Linear(configs.feat_dim, configs.tran_dim),
            ActivateFun(configs)
        )
        self.image_change = nn.Sequential(
            nn.Linear(self.image_model.get_output_dim(), configs.tran_dim),
            ActivateFun(configs)
        )
        self.image_cls_change = nn.Sequential(
            nn.Linear(self.image_model.get_output_dim(), configs.tran_dim),
            ActivateFun(configs)
        )

        self.transformer_embedding_layernorm = nn.Sequential(
            nn.LayerNorm(configs.tran_dim),
            nn.Dropout(configs.l_dropout)
        )

        transformer_encoder_layer = nn.TransformerEncoderLayer(
            d_model=configs.tran_dim,
            nhead=configs.tran_dim // 64,
            dim_feedforward=configs.tran_dim * 4
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=transformer_encoder_layer,
            num_layers=configs.tran_num_layers
        )

        if self.fuse_type == 'att':
            self.output_attention = nn.Sequential(
                nn.Linear(configs.tran_dim, configs.tran_dim // 2),
                ActivateFun(configs),
                nn.Linear(configs.tran_dim // 2, 1)
            )

    def forward(self, query, query_mask, image_input, image_mask,
                query_seg, query_len, seq_len, doc_len, adj):
        """
        若image_input=None，则只走文本分支
        """
        # 先把query_mask, image_mask都转到 GPU，防止cat()时出现cpu/cuda混合
        if query_mask is not None:
            query_mask = query_mask.to(DEVICE)
        if image_mask is not None:
            image_mask = image_mask.to(DEVICE)

        # ============== 若不传图像，则 image_input=None，直接只做文本 =================
        if image_input is None:
            text_encoder = self.text_model(query, query_mask, query_seg, query_len, seq_len, doc_len)
            text_init = self.text_change(text_encoder)
            doc_sents_h, mask_doc, query_h = self.ClauseAtten(text_init, query_len, seq_len, doc_len)
            text_image_output = self.gnn(doc_sents_h, doc_len, adj)
            return text_image_output, query_h

        # ============== 否则，多模态处理 =========================
        text_encoder = self.text_model(query, query_mask, query_seg, query_len, seq_len, doc_len)
        text_init = self.text_change(text_encoder)
        bs, max_seq, hidden_dim = text_init.size()

        image_input = image_input.clone().detach()
        bsz, nums, c, h, w = image_input.size()
        image_input = image_input.view(-1, c, h, w)
        image_encoder, image_cls, image_cls_fused = self.image_model(image_input)

        if self.image_output_type == 'all':
            image_encoder = image_encoder.contiguous().view(image_encoder.size(0), -1, image_encoder.size(1))
            image_encoder_init = self.image_change(image_encoder)
            image_cls_init = self.image_cls_change(image_cls)
            image_init = torch.cat((image_cls_init.unsqueeze(1), image_encoder_init), dim=1)
            image_init = image_init.view(bsz, nums, image_init.size(1), image_init.size(2))
            image_init = image_init.view(bsz, -1, image_init.size(2))
        else:
            image_cls_init = self.image_cls_change(image_cls)
            image_init = image_cls_init.view(bsz, nums, image_cls_init.size(1))

        extended_attention_mask = get_extended_attention_mask(image_mask, image_init.size()).to(DEVICE)
        image_init = self.image_encoder(
            image_init,
            attention_mask=None,
            head_mask=None,
            encoder_hidden_states=None,
            encoder_attention_mask=extended_attention_mask,
            past_key_values=None,
            use_cache=self.use_cache,
            output_attentions=self.text_config.output_attentions,
            output_hidden_states=(self.text_config.output_hidden_states),
            return_dict=self.text_config.use_return_dict
        )
        image_init = image_init.last_hidden_state

        text_image_cat = torch.cat((text_init, image_init), dim=1)
        text_image_mask = torch.cat((query_mask, image_mask), dim=1)
        extended_attention_mask = get_extended_attention_mask(text_image_mask, text_image_cat.size()).to(DEVICE)

        text_image_transformer = self.text_image_encoder(
            text_image_cat,
            attention_mask=extended_attention_mask,
            head_mask=None,
            encoder_hidden_states=None,
            encoder_attention_mask=extended_attention_mask,
            past_key_values=None,
            use_cache=self.use_cache,
            output_attentions=self.text_config.output_attentions,
            output_hidden_states=(self.text_config.output_hidden_states),
            return_dict=self.text_config.use_return_dict
        )
        text_image_transformer = text_image_transformer.last_hidden_state

        text_features = text_image_transformer[:, :max_seq, :]
        image_feature = text_image_transformer[:, max_seq:, :]

        doc_sents_h, mask_doc, query_h = self.ClauseAtten(text_features, query_len, seq_len, doc_len)
        _, max_doc_len, _, _ = doc_sents_h.size()

        image_feature = image_feature.unsqueeze(1).expand(-1, max_doc_len, -1, -1)
        text_image_transformer = torch.cat((doc_sents_h, image_feature), dim=2)

        if self.fuse_type == 'max':
            text_image_output = torch.max(text_image_transformer, dim=2)[0]
        elif self.fuse_type == 'att':
            text_image = self.image_text_cross(doc_sents_h, image_feature)
            img_mask = image_mask.unsqueeze(1).expand(-1, max_doc_len, -1).to(DEVICE)
            text_img_mask = torch.cat((mask_doc, img_mask), dim=2)
            text_image_alpha = self.output_attention(text_image_transformer).squeeze(-1)
            text_img_mask = 1 - text_img_mask
            text_image_alpha = text_image_alpha.to(torch.float32)
            text_image_alpha.data.masked_fill(text_img_mask.bool(), -9e5)
            text_image_alpha = F.softmax(text_image_alpha, dim=-1).unsqueeze(-1).repeat(
                1, 1, 1, text_image_transformer.size(-1)
            )
            output = (text_image_alpha * text_image_transformer).sum(dim=2)
            text_image_output = self.weight1 * output + self.weight2 * text_image
        elif self.fuse_type == 'ave':
            text_image_length = text_image_transformer.size(2)
            text_image_output = torch.sum(text_image_transformer, dim=2) / text_image_length
        else:
            raise Exception('fuse_type设定错误')

        text_image_output = self.gnn(text_image_output, doc_len, adj)
        return text_image_output, query_h


class Pre_Predictions(nn.Module):
    def __init__(self, configs):
        super(Pre_Predictions, self).__init__()
        self.feat_dim = 1536
        self.out_e = nn.Linear(self.feat_dim, 1)

    def forward(self, doc_sents_h):
        pred_e = self.out_e(doc_sents_h).squeeze(-1)
        pred_e = torch.sigmoid(pred_e)
        return pred_e


class ActivateFun(nn.Module):
    def __init__(self, configs):
        super(ActivateFun, self).__init__()
        self.activate_fun = configs.activate_fun

    def _gelu(self, x):
        return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

    def forward(self, x):
        if self.activate_fun == 'relu':
            return torch.relu(x)
        elif self.activate_fun == 'gelu':
            return self._gelu(x)
        else:
            return x


def get_extended_attention_mask(attention_mask, input_shape):
    if attention_mask is None:
        return None
    if attention_mask.dim() == 3:
        extended_attention_mask = attention_mask[:, None, :, :]
    elif attention_mask.dim() == 2:
        extended_attention_mask = attention_mask[:, None, None, :]
    else:
        raise ValueError("Wrong shape for attention_mask")
    extended_attention_mask = extended_attention_mask.to(dtype=torch.float32)
    extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
    return extended_attention_mask


class CrossAttention(nn.Module):
    def __init__(self, in_dim1, in_dim2, k_dim, v_dim, num_heads):
        super(CrossAttention, self).__init__()
        self.num_heads = num_heads
        self.k_dim = k_dim
        self.v_dim = v_dim
        self.proj_q1 = nn.Linear(in_dim1, k_dim * num_heads, bias=False)
        self.proj_k2 = nn.Linear(in_dim2, k_dim * num_heads, bias=False)
        self.proj_v2 = nn.Linear(in_dim2, v_dim * num_heads, bias=False)
        self.proj_o = nn.Linear(v_dim * num_heads, in_dim1)
        
    def forward(self, x1, x2, mask=None):
        batch_size, max_doc_len, seq_len1, in_dim1 = x1.size()
        _, _,seq_len2, in_dim2 = x2.size()
        x1 = x1.reshape(-1, seq_len1, in_dim1)
        x2 = x2.reshape(-1, seq_len2, in_dim2)
        q1 = self.proj_q1(x2).reshape(batch_size * max_doc_len, seq_len2, self.num_heads, self.k_dim).permute(0, 2, 1, 3)
        k2 = self.proj_k2(x1).reshape(batch_size * max_doc_len, seq_len1, self.num_heads, self.k_dim).permute(0, 2, 3, 1)
        v2 = self.proj_v2(x1).reshape(batch_size * max_doc_len, seq_len1, self.num_heads, self.v_dim).permute(0, 2, 1, 3)       
        attention = torch.matmul(q1, k2) / self.k_dim ** 0.5         
        if mask is not None:
            attention = attention.masked_fill(mask == 0, -1e9)        
        attention = F.softmax(attention, dim=-1)
        output = torch.matmul(attention, v2).permute(0, 2, 1, 3).contiguous().reshape(batch_size * max_doc_len, seq_len2, -1)
        output = self.proj_o(output)
        output = output.reshape(batch_size, max_doc_len, seq_len2, in_dim1)
        output = output.mean(dim=2) 
        return output