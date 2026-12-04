import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import get_config
from dataset import BilingualDataset, causal_mask
from model import build_transformer
from train import get_dataset, get_model
from tokenizers import Tokenizer


def greedy_decode(model , source , source_mask , tokenizer_src, tokenizer_target,max_len,device):
    sos_idx = tokenizer_target.token_to_id('[SOS]')
    eos_idx = tokenizer_target.token_to_id('[EOS]')
    
    encoder_output = model.encode(source,source_mask)
    decoder_input = torch.empty(1,1).fill_(sos_idx).type_as(source).to(device)
    
    while True:
        if decoder_input.size(1) ==  max_len:
            break
        
        decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(device)
        out = model.decode(encoder_output,source_mask,decoder_input,decoder_mask)
        prob = model.project(out[:,-1])
        _, next_word = torch.max(prob,dim = 1)
        decoder_input = torch.cat(
            [
                decoder_input,
                torch.empty(1,1).type_as(source).fill_(next_word.item()).to(device)
            ],
            dim = 1
        )
        
        if next_word == eos_idx:
            break
        
    return decoder_input.squeeze(0)

def run_validation():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device : {device}')
    config = get_config()
    
    _ , val_dataloader , tokenizer_src, tokenizer_target = get_dataset(config)
    
    model = get_model(config, tokenizer_src.get_vocab_size(),tokenizer_target.get_vocab_size()).to(device)
    state = torch.load("tmodel_19.pt", map_location=device,weights_only=False)
    model.load_state_dict(state['model_state_dict'])
    model.eval()
    
    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer_target.token_to_id('[PAD]'), label_smoothing=0.1).to(device)
    
    total_loss = 0
    num_batches = 0
    
    print("\n Running Validation ")
    with torch.no_grad():
        for batch in tqdm(val_dataloader, desc="Validating"):
            encoder_input = batch['encoder_input'].to(device)
            decoder_input = batch['decoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)
            decoder_mask = batch['decoder_mask'].to(device)
            label = batch['label'].to(device)
            
            # Forward pass
            encoder_output = model.encode(encoder_input,encoder_mask)
            decoder_output = model.decode(encoder_output,encoder_mask,decoder_input,decoder_mask)
            proj_output = model.project(decoder_output)
            
            loss = loss_fn(proj_output.view(-1,tokenizer_target.get_vocab_size()),label.view(-1))
            total_loss += loss.item()
            num_batches += 1
            
            
            if num_batches <= 10:
                model_out = greedy_decode(model,encoder_input,encoder_mask,tokenizer_src,tokenizer_target,config['seq_len'], device)
                src_text = batch['src_text'][0]    
                target_text = batch['target_text'][0]
                predicted_text = tokenizer_target.decode(model_out.detach().cpu().numpy())
                print("\n" + "-"*60)
                print(f"SOURCE : {src_text}")    
                print(f"TARGET : {target_text}")    
                print(f"PREDICTED : {predicted_text}") 
                print("-"*60)   
            
        avg_loss = total_loss / num_batches
        print(f"Average validation loss : {avg_loss:.4f}")
        
if __name__ == "__main__":
    run_validation()
