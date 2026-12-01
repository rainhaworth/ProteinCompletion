# eval by FID
import numpy as np
from scipy.linalg import sqrtm
import argparse
import torch
import os

from utils.model_bidirectional import BidirectionalCausalLM
from utils.model_esmlike import ESMlikeLM
from utils.data import make_gen_from_ext
from utils.utils import print_time, set_env, set_seed, load_model_checkpoint, create_tokenizer_custom
from utils.generation import (
    decode_token_ids,
    gen_step_esmlike,
    make_inference_mask,
    gen_step_atp,
    make_sample_fn,
    resolve_terminal_ids,
    update_generation_state,
)
from utils.metrics import amino_acid_composition_entropy, cross_entropy_to_perplexity

VALID_AAS = 'ACDEFGHIKLMNPQRSTVWY' # restrict generation to 20 standard amino acids

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--rng-seed', type=int, default=42)
    parser.add_argument('--rng-deterministic', default=True, type=lambda x: (str(x).lower() == 'true'))
    parser.add_argument('--p', type=float, default=0.95)
    parser.add_argument('--data', type=str, default='./data/uniprot_sprot.fasta')
    parser.add_argument('--tokenizer', type=str, default='./tokenizer-uniref.json')
    parser.add_argument('--sample', choices=['nucleus', 'greedy'], default='nucleus')
    parser.add_argument('--config', type=str, default='config-medium.json')
    parser.add_argument('--model_type', choices=['atp', 'esm'], default='atp')
    parser.add_argument('--output', default='./out.tsv')
    parser.add_argument('--max-samples', type=int, default=100)
    parser.add_argument('--min-length', type=int, default=100)
    parser.add_argument('--max-length', type=int, default=1000)
    args = parser.parse_args(argv)

    if args.max_samples < 0:
        raise ValueError('--max-samples cannot be negative')
    if args.min_length < 1 or args.max_length < args.min_length:
        raise ValueError('Invalid sequence-length bounds')
    if args.model_type == 'atp' and args.min_length < 2:
        raise ValueError('--min-length must be at least 2 for ATP')

    if args.model_type == 'atp':
        model_class = BidirectionalCausalLM
        gen_step = gen_step_atp#gen_step_bidirectional
    else:
        model_class = ESMlikeLM
        gen_step = gen_step_esmlike
    
    set_env()
    set_seed(args.rng_seed, deterministic=args.rng_deterministic)

    if not torch.cuda.is_available():
        print('falling back to cpu')
        args.device = 'cpu'

    device = torch.device(args.device)

    # load everything

    with print_time('loading model'):
        model = load_model_checkpoint(
            model_class, args.config, device, args.weights
        )

    with print_time('loading tokenizer'):
        tokenizer = create_tokenizer_custom(file=args.tokenizer)
        bos_id, eos_id = resolve_terminal_ids(tokenizer)

        mask_id = None
        if args.model_type == 'esm':
            mask_id = tokenizer.token_to_id('<mask>')
            if mask_id is None:
                raise ValueError('Tokenizer does not define a <mask> token')

        # get valid token IDs; does not work with proper BPE
        # this excludes terminals, which are handled later
        valid_ids = set(tokenizer.encode(VALID_AAS).ids)
        invalid_ids = [
            token_id
            for token_id in range(model.config.vocab_size)
            if token_id not in valid_ids
        ]

    with print_time('loading datasets'):
        dataset = make_gen_from_ext(args.data)

    sample_fn = make_sample_fn(args.sample, args.p)

    # run eval
    
    model.eval()

    output_parent = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(output_parent, exist_ok=True)

    with print_time('evaluating'), open(args.output, 'w') as outf, torch.inference_mode():
        outf.write('generated %\tcontiguous\tfully-visible reconstruction PPL\tAA composition entropy\tidx\tseq\n')
        prev_seq = None
        evaluated_sequences = 0

        embs_nat = []
        embs_gen = []
        
        for seq, _ in dataset:
            if seq == prev_seq: continue
            if len(seq) < args.min_length or len(seq) > args.max_length: continue
            if len(seq) > model.config.n_ctx: continue

            if evaluated_sequences % 10 == 0: print(evaluated_sequences)

            prev_seq = seq
            print('nat:', prev_seq)

            # make random fragmented mask, 20% of seq
            # TODO: allow testing on real binding site mask
            keep_sz = max(1, int(len(prev_seq) * 0.2))
            keep_idx = np.sort(np.random.choice(range(len(prev_seq)), keep_sz, replace=False))

            # make tensors
            seq = tokenizer.encode(prev_seq).ids
            if len(seq) != len(prev_seq):
                raise ValueError(
                    'Completion requires a tokenizer with one token per residue'
                )
            seq = torch.tensor(seq).to(device)
            seq = seq[None,:]
            seq_old = seq.clone()
            idxs = torch.tensor(keep_idx).to(device)

            # generate complete seq
            # TODO: unit test to confirm no corner cases where some residues are not generated
            gen_steps = len(prev_seq) - keep_sz
            for gs in range(gen_steps): # removed tqdm
                # generate next token
                gen_kwargs = {'mask_id': mask_id} if args.model_type == 'esm' else {}
                if args.model_type == 'atp':
                    gen_kwargs.update(bos_id=bos_id, eos_id=eos_id)
                new_token, new_pos = gen_step(
                    model,
                    seq,
                    idxs,
                    device,
                    invalid_ids,
                    sample_fn=sample_fn,
                    predict_terminals=False,
                    **gen_kwargs,
                )
                if new_token is None:
                    raise RuntimeError(
                        f'Generation stopped after {gs} of {gen_steps} steps'
                    )

                # update seq and idxs
                seq, idxs = update_generation_state(
                    seq, idxs, new_token, new_pos
                )

            if idxs.numel() != seq.size(1):
                raise RuntimeError(
                    'Generation ended before every hidden position was filled'
                )

            seq_str = decode_token_ids(tokenizer, seq.squeeze(0))
            if len(seq_str) != seq.size(1):
                raise ValueError(
                    'Decoded sequence length does not match residue indices'
                )

            print('gen:', seq_str)

            # get embeddings for both seqs; need to skip LM head
            idxs = list(range(seq.size(1)))
            mask = make_inference_mask(seq.size(1), idxs, device, seq.size(1))
            with torch.inference_mode():
                # output should be (1, L, D)
                emb_nat = model.transformer(seq_old, attention_mask=mask)[0]
                emb_gen = model.transformer(seq, attention_mask=mask)[0]
                
            # convert to (L, D) then mean pool to (D) vector
            emb_nat = emb_nat.squeeze(0).mean(0)
            emb_gen = emb_gen.squeeze(0).mean(0)

            # make sure to take off cuda graph then store in list
            embs_nat.append(emb_nat.numpy(force=True))
            embs_gen.append(emb_gen.numpy(force=True))

            evaluated_sequences += 1
            if args.max_samples and evaluated_sequences >= args.max_samples:
                break

        # finally, we have a list of vectors we can compute FID with
        # TODO: add PCA if necessary
        embs_nat = np.stack(embs_nat)
        embs_gen = np.stack(embs_gen)

        mu_nat = embs_nat.mean(0)
        mu_gen = embs_gen.mean(0)
        sigma_nat = np.cov(embs_nat.T)
        sigma_gen = np.cov(embs_gen.T)

        fid = np.pow(np.linalg.norm(mu_nat - mu_gen), 2) + np.linalg.trace(sigma_nat + sigma_gen - 2 * sqrtm(sigma_nat @ sigma_gen))

        print('generated vs natural FID:', fid)

    if evaluated_sequences == 0:
        raise ValueError('No sequences satisfied the evaluation filters')

if __name__ == '__main__':
    main()
    print('done.')
