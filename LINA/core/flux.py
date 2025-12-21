import torch
import numpy as np
from diffusers import FluxPipeline
from .base import LINAModelBase
from ..utils.parser import get_relation_mask_span


class LINAModelFlux(LINAModelBase):
    def __init__(self, model_path, device, dtype):
        super().__init__(model_path, device, dtype)
        self.pipe = FluxPipeline.from_pretrained(model_path, torch_dtype=dtype).to(device)

        self.tokenizer_t5 = self.pipe.tokenizer_2
        self.t5_max_length = 512

        # Ensure submodules are on device
        self.pipe.vae.to(device, dtype=dtype)
        self.pipe.transformer.to(device, dtype=dtype)

    def _find_token_indices_t5(self, prompt, char_start, char_end):
        encoded = self.tokenizer_t5(
            prompt, padding="max_length", max_length=self.t5_max_length,
            truncation=True, return_tensors="pt"
        )
        input_ids = encoded.input_ids[0]

        search_cursor = 0
        matched_indices = []

        for idx, token_id in enumerate(input_ids):
            if token_id == self.tokenizer_t5.eos_token_id: break
            if token_id == 0: break

            token_text = self.tokenizer_t5.decode([token_id], skip_special_tokens=True)
            if not token_text: continue

            found_start = prompt.find(token_text.strip(), search_cursor)
            if found_start != -1:
                if found_start - search_cursor > 5: continue
                found_end = found_start + len(token_text.strip())
                search_cursor = found_end
                overlap = max(0, min(found_end, char_end) - max(found_start, char_start))
                if overlap > 0:
                    matched_indices.append(idx)
        return matched_indices

    def generate_embeddings(self, prompt):
        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
            prompt_embeds, pooled_prompt_embeds, text_ids = self.pipe.encode_prompt(
                prompt=prompt, prompt_2=prompt, device=self.device,
                num_images_per_prompt=1, max_sequence_length=self.t5_max_length
            )
        return prompt_embeds, pooled_prompt_embeds, text_ids

    def process_intervention(self, prompt, gamma_1):
        parse_res = get_relation_mask_span(prompt)
        if not parse_res:
            return None

        _, char_start, char_end = parse_res
        prompt_neutral = prompt[:char_start] + "and" + prompt[char_end:]
        token_indices = self._find_token_indices_t5(prompt, char_start, char_end)

        c_embeds, c_pooled, c_ids = self.generate_embeddings(prompt)
        u_embeds, u_pooled, u_ids = self.generate_embeddings("")
        n_embeds, n_pooled, n_ids = self.generate_embeddings(prompt_neutral)

        c_prime_embeds = c_embeds.clone()
        if token_indices:
            diff = c_embeds - u_embeds
            for idx in token_indices:
                if idx < c_embeds.shape[1]:
                    intervention_vector = diff[0, idx, :] * gamma_1
                    c_prime_embeds[0, idx, :] = c_embeds[0, idx, :] + intervention_vector

        return {
            "neutral_prompt": prompt_neutral,
            "u": (u_embeds.cpu(), u_pooled.cpu(), u_ids.cpu()),
            "c_prime": (c_prime_embeds.cpu(), c_pooled.cpu(), c_ids.cpu()),
            "n": (n_embeds.cpu(), n_pooled.cpu(), n_ids.cpu())
        }

    def _calculate_shift(self, image_seq_len, base_seq_len=256, max_seq_len=4096, base_shift=0.5, max_shift=1.15):
        m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
        b = base_shift - m * base_seq_len
        return image_seq_len * m + b

    def generate(self, prompt, config):
        # Defaults
        gamma_0 = config.gamma_0 if config.gamma_0 is not None else 4.5
        steps = config.num_inference_steps if config.num_inference_steps is not None else 50

        generator = torch.Generator(device=self.device).manual_seed(config.seed)

        # Phase 1
        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
            lina_data = self.process_intervention(prompt, config.gamma_1)

        # Prepare Latents
        num_channels = self.pipe.transformer.config.in_channels // 4
        latents, latent_image_ids = self.pipe.prepare_latents(
            batch_size=1, num_channels_latents=num_channels,
            height=config.height, width=config.width, dtype=self.dtype,
            device=self.device, generator=generator
        )

        # Scheduler Setup
        image_seq_len = latents.shape[1]
        mu = config.shift if config.shift is not None else self._calculate_shift(image_seq_len)
        sigmas = np.linspace(1.0, 1 / steps, steps)
        self.pipe.scheduler.set_timesteps(steps, device=self.device, mu=mu, sigmas=sigmas)
        timesteps = self.pipe.scheduler.timesteps

        # Fallback if Phase 1 failed
        if lina_data is None:
            return self.pipe(prompt, num_inference_steps=steps, generator=generator).images[0]

        # Phase 2: Online Sampling (Serial Strategy)
        def prep(d):
            return [x.to(self.device, dtype=self.dtype) for x in d]

        u_embeds, u_pooled, u_ids = prep(lina_data['u'])
        c_embeds, c_pooled, c_ids = prep(lina_data['c_prime'])
        n_embeds, n_pooled, n_ids = prep(lina_data['n'])

        internal_guidance = torch.full([1], 3.5, device=self.device, dtype=self.dtype)
        gamma_2 = config.gamma_2_ratio * gamma_0

        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
            for i, t in enumerate(timesteps):
                vec_t = t.expand(1).to(self.device, dtype=self.dtype) / 1000.0

                # Serial Pass 1: Unconditional
                noise_u = self.pipe.transformer(
                    hidden_states=latents, timestep=vec_t, guidance=internal_guidance,
                    encoder_hidden_states=u_embeds, pooled_projections=u_pooled,
                    txt_ids=u_ids, img_ids=latent_image_ids, return_dict=False
                )[0]

                # Serial Pass 2: Intervened
                noise_c_prime = self.pipe.transformer(
                    hidden_states=latents, timestep=vec_t, guidance=internal_guidance,
                    encoder_hidden_states=c_embeds, pooled_projections=c_pooled,
                    txt_ids=c_ids, img_ids=latent_image_ids, return_dict=False
                )[0]

                # Serial Pass 3: Neutral
                noise_n = self.pipe.transformer(
                    hidden_states=latents, timestep=vec_t, guidance=internal_guidance,
                    encoder_hidden_states=n_embeds, pooled_projections=n_pooled,
                    txt_ids=n_ids, img_ids=latent_image_ids, return_dict=False
                )[0]

                guidance_1 = gamma_0 * (noise_c_prime - noise_u)
                guidance_2 = gamma_2 * (noise_c_prime - noise_n)
                final_noise_pred = noise_u + guidance_1 + guidance_2

                latents = self.pipe.scheduler.step(final_noise_pred, t, latents, return_dict=False)[0]

            # Decode
            latents = self.pipe._unpack_latents(latents, config.height, config.width, self.pipe.vae_scale_factor)
            latents = (latents / self.pipe.vae.config.scaling_factor) + self.pipe.vae.config.shift_factor
            image = self.pipe.vae.decode(latents, return_dict=False)[0]
            image = self.pipe.image_processor.postprocess(image, output_type='pil')[0]

        return image