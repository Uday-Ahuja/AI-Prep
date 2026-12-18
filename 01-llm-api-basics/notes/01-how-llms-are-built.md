# How LLMs are built and used
Status: cleaned   Source: Andrej Karpathy, "Intro to Large Language Models" (video), own notes   Date: 2026-12-18

## TL;DR
- An LLM is two files: a parameters file and a small program (run.c or run.py) that runs it.
- Stage 1 compresses about 10 TB of text into a roughly 140 GB parameters file, using about 6000 GPUs for about $2M. The result is a base model.
- Stage 2 fine-tunes the base model on a smaller set of high-quality labelled data. The result is an assistant model.
- Models call tools (browser, calculator, Python, image generation) instead of doing everything in their weights.
- The LLM OS diagram treats the model as a CPU, the context window as RAM and the file system as disk.

## Key terms
- Parameters: the trained weights, stored as one large file (about 140 GB in the example).
- run.c / run.py: the small code file that loads the parameters and runs the model.
- Base model: the output of stage 1.
- Assistant model: the output of stage 2, fine-tuned on ideal question and answer data.
- Fine-tuning: further training of the base model on a small, high-quality dataset.
- Comparison label: a human picks the better of several model answers instead of writing one.
- RLHF: reinforcement learning from human feedback, built on comparison labels.
- System 1: fast, automatic, unconscious thinking, for example 2+2.
- System 2: slow, conscious, effortful, logical thinking, for example 27×14.
- Context window: the model's working memory, shown as RAM in the LLM OS diagram.
- LLM OS: a view of the LLM as the core of an operating system that coordinates tools, memory and I/O.

## Explanation
### Two files
An LLM has two parts: the parameters, and the code (run.c or run.py) that runs them.

### Stage 1: pretraining
My notes mark this as a yearly job.
1. Download about 10 TB of text.
2. Get a cluster of about 6000 GPUs.
3. Compress the text into a neural network (about $2M).
4. Obtain the base model: a parameters file of about 140 GB.

### Stage 2: fine-tuning
Train the base model on high-quality data (my notes say "100 files", see Gaps) to get the fine-tuned model. The process is a loop:
1. Write the labelling instructions.
2. Collect high-quality ideal question and answer responses.
3. Fine-tune the base model on this data.
4. Obtain the assistant model.
5. Run evaluations.
6. Deploy.
7. Monitor, collect misbehaviours, go back to step 1.

### Labels: ideal answers vs comparisons
The first label type is a written ideal answer (implied, see Gaps). The second is a comparison. Comparing answers is easier than writing them. Asking a human to choose between responses feeds reinforcement learning from human feedback (RLHF), which my notes credit to OpenAI.

### Tools
Models use tools to complete tasks: web browsing, image creation, mathematics and more.

### System 1 and System 2
- System 1 handles simple cases quickly, by instinct, with little or no effort. It is unconscious thinking. Example: 2+2.
- System 2 is conscious, rational and slower. It compares options and moves logically, and it takes effort. Example: 27×14.
- [added] The framing comes from Kahneman's "Thinking, Fast and Slow".

### LLM OS
The diagram maps a computer onto an LLM.

| Computer part | LLM OS equivalent |
|---|---|
| CPU | LLM |
| RAM | Context window (inside the LLM box) |
| Disk | File system (+ embeddings) |
| Software 1.0 tools ("classical computer") | Calculator, Python interpreter, terminal |
| Peripheral devices I/O | Video, audio (two-way arrows) |
| Ethernet | Browser, other LLMs |

[added] Embeddings sit on the disk side of this picture: relevant files are fetched and placed into the context window. That is the idea behind RAG (topic 03).

## Code
No code in these notes.

## Common mistakes
- [added] Treating the parameters file as a stored copy of the training text. It is a lossy compression of patterns, so the model cannot look text up verbatim.
- [added] Mixing up the stages. Stage 1 learns from huge, mixed-quality text. Stage 2 shapes the model into an assistant with small, curated data.
- [added] Assuming the model does System 2 reasoning by default. Plain next-token generation behaves like System 1.

## Self-test
1. What are the two files that make up an LLM?
   Answer: the parameters file and the code that runs it (run.c or run.py).
2. Give the rough stage 1 numbers.
   Answer: about 10 TB of text, about 6000 GPUs, about $2M, about 140 GB of parameters.
3. Why use comparison labels?
   Answer: comparing answers is easier for humans than writing ideal ones.
4. Which of 2+2 and 27×14 is System 1?
   Answer: 2+2. 27×14 needs System 2.
5. In the LLM OS diagram, what maps to RAM and what maps to disk?
   Answer: the context window is RAM, the file system (+ embeddings) is disk.

## Gaps
- "Train on high quality data ex 100 files" is unclear. [added] My recollection is that the video says around 100,000 conversations, not files. Check the video.
- "Every year" is attached to stage 1 only. Confirm against the video, since stage 2 is a loop and may run far more often.
- The numbers are not tied to a model. [added] I believe they describe a Llama 2 70B example, so treat them as one example, not constants.
- The first label type is never named. I assumed it means ideal written answers.
- RLHF is credited to OpenAI in the notes. Verify before quoting, since the method is broader than one company.
- "Web scrapping" under tools probably means browsing or search. Confirm.
- Dictation fixes I made: "Daya" to data, "Fine tine" to fine-tune, "6000 GP" to GPUs.