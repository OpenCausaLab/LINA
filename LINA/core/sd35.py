import torch
from diffusers import StableDiffusion3Pipeline
from .base import LINAModelBase
from ..utils.parser import get_relation_mask_span


class LINAModelSD35(LINAModelBase):
    def __init__(self, model_path, device, dtype):
        super().__init__(model_path, device, dtype)
        self.pipe = StableDiffusion3Pipeline.from_pretrained(
            model_path,
            torch_dtype=dtype
        ).to(device)

        # Tokenizer setup
        self.tokenizer_clip_g = self.pipe.tokenizer_2
        self.tokenizer_t5 = self.pipe.tokenizer_3
        self.clip_g_len = 77
        self.t5_len = 256

    def _find_token_indices(self, tokenizer, prompt, char_start, char_end, offset_base=0):
        encoded = tokenizer(
            prompt, padding="max_length", max_length=self.clip_g_len if offset_base == 0 else self.t5_len,
            truncation=True, return_tensors="pt"
        )
        input_ids = encoded.input_ids[0]

        search_cursor = 0
        matched_indices = []

        for idx, token_id in enumerate(input_ids):
            if token_id in [tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id]:
                continue
            if token_id == 0: break

            token_text = tokenizer.decode([token_id], skip_special_tokens=True)
            if not token_text: continue

            found_start = prompt.find(token_text, search_cursor)
            if found_start != -1:
                found_end = found_start + len(token_text)
                search_cursor = found_end
                overlap = max(0, min(found_end, char_end) - max(found_start, char_start))
                if overlap > 0:
                    matched_indices.append(idx + offset_base)

        return matched_indices

    def get_dual_encoder_indices(self, prompt, char_start, char_end):
        indices_clip = self._find_token_indices(self.tokenizer_clip_g, prompt, char_start, char_end, 0)
        indices_t5 = self._find_token_indices(self.tokenizer_t5, prompt, char_start, char_end, self.clip_g_len)
        return indices_clip + indices_t5

    def generate_embeddings(self, prompt):
        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
            prompt_embeds, negative_prompt_embeds, _, _ = self.pipe.encode_prompt(
                prompt=prompt, prompt_2=prompt, prompt_3=prompt,
                device=self.device, num_images_per_prompt=1,
                do_classifier_free_guidance=True, negative_prompt=""
            )
        return prompt_embeds, negative_prompt_embeds

    def process_intervention(self, prompt, gamma_1):
        parse_res = get_relation_mask_span(prompt)
        if not parse_res:
            return None

        _, char_start, char_end = parse_res
        prompt_neutral = prompt[:char_start] + "and" + prompt[char_end:]
        token_indices = self.get_dual_encoder_indices(prompt, char_start, char_end)

        c, u = self.generate_embeddings(prompt)
        c_neutral, _ = self.generate_embeddings(prompt_neutral)

        c_prime = c.clone()
        if token_indices:
            diff = c - u
            for idx in token_indices:
                if idx < c.shape[1]:
                    intervention_vector = diff[0, idx, :] * gamma_1
                    c_prime[0, idx, :] = c[0, idx, :] + intervention_vector

        return {
            "neutral_prompt": prompt_neutral,
            "u": u.cpu(),
            "c_prime": c_prime.cpu(),
            "c_neutral": c_neutral.cpu()
        }

    def get_pooled_embeds(self, prompt):
        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
            _, _, pooled, _ = self.pipe.encode_prompt(
                prompt=prompt, prompt_2=prompt, prompt_3=prompt,
                device=self.device, do_classifier_free_guidance=False
            )
        return pooled

    def generate(self, prompt, config):
        # Defaults
        gamma_0 = config.gamma_0 if config.gamma_0 is not None else 4.5
        shift = config.shift if config.shift is not None else 3.0
        steps = config.num_inference_steps if config.num_inference_steps is not None else 28

        generator = torch.Generator(device=self.device).manual_seed(config.seed)

        # Phase 1
        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
            lina_data = self.process_intervention(prompt, config.gamma_1)

        if lina_data is None:
            # Fallback
            return self.pipe(prompt, num_inference_steps=steps, guidance_scale=gamma_0, generator=generator).images[0]

        # Prepare Embeddings
        seq_u = lina_data['u'].to(self.device, dtype=self.dtype)
        seq_c_prime = lina_data['c_prime'].to(self.device, dtype=self.dtype)
        seq_c_neutral = lina_data['c_neutral'].to(self.device, dtype=self.dtype)

        pooled_u = self.get_pooled_embeds("").to(self.dtype)
        pooled_c_prime = self.get_pooled_embeds(prompt).to(self.dtype)
        pooled_c_neutral = self.get_pooled_embeds(lina_data['neutral_prompt']).to(self.dtype)

        # Phase 2: Online Sampling
        original_shift = self.pipe.scheduler.config.shift
        self.pipe.scheduler.config.shift = shift

        latents = self.pipe.prepare_latents(
            batch_size=1, num_channels_latents=self.pipe.transformer.config.in_channels,
            height=config.height, width=config.width, dtype=self.dtype,
            device=self.device, generator=generator
        )

        self.pipe.scheduler.set_timesteps(steps, device=self.device)
        timesteps = self.pipe.scheduler.timesteps
        gamma_2 = config.gamma_2_ratio * gamma_0

        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
            for i, t in enumerate(timesteps):
                # Batch Strategy: Concatenate u, c', neutral
                latent_model_input = torch.cat([latents] * 3)
                timestep = t.expand(latent_model_input.shape[0])

                prompt_embeds_input = torch.cat([seq_u, seq_c_prime, seq_c_neutral])
                pooled_embeds_input = torch.cat([pooled_u, pooled_c_prime, pooled_c_neutral])

                noise_pred = self.pipe.transformer(
                    hidden_states=latent_model_input,
                    timestep=timestep,
                    encoder_hidden_states=prompt_embeds_input,
                    pooled_projections=pooled_embeds_input,
                    return_dict=False,
                )[0]

                noise_u, noise_c_prime, noise_neutral = noise_pred.chunk(3)

                guidance_1 = gamma_0 * (noise_c_prime - noise_u)
                guidance_2 = gamma_2 * (noise_c_prime - noise_neutral)
                final_noise_pred = noise_u + guidance_1 + guidance_2

                latents = self.pipe.scheduler.step(final_noise_pred, t, latents, return_dict=False)[0]

            # Decode
            latents_decoded = (latents / self.pipe.vae.config.scaling_factor) + self.pipe.vae.config.shift_factor
            image_tensor = self.pipe.vae.decode(latents_decoded, return_dict=False)[0]
            image = self.pipe.image_processor.postprocess(image_tensor.detach(), output_type='pil')[0]

        self.pipe.scheduler.config.shift = original_shift
        return image