# Mute Caveman

Type without touching the computer or making a sound. No wearable involved, just lip reading and a small vision model.

Made for Hack the North 2026. It is unfinished. I didn't anticipate the amount of training data I would need to make the model usable. The final version uses 1 hour of audio compared to the desired 30 hours the research paper used.

A simplified recreation of [VALLR](https://arxiv.org/abs/2503.21408). It first preprocesses video to get the speaker's mouth crop, then predicts phonemes (units of sound), then uses an LLM to reconstruct the sentence from the phonemes. Supposedly this approach requires far less training data to converge. Although the VALLR paper is sketchy and I suspect it is inaccurate and/or the results are forged.
