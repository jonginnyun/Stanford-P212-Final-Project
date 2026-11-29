# AGENTS.md

Shared instructions for coding agents (Codex, Claude Code, Cursor, …) working in
this repo. HumanThis file is for the things we otherwise re-explain at the start of every session.

## Declaration of the Project
- This repo is for the final project of Physics 212. 
- The evinced AI/LLM policy is as below:
  - AI/LLM policy: You are welcome to use AI in your project. If you do so you must
  append a detailed “AI Statement” to your paper explaining exactly how you used AI in
  your project. In any event you should write your paper by yourself.
  - Remember that your work on this project is subject to the Stanford Honor Code, as is all
  your academic work at Stanford.

## Logging every prompts
- Per AI/LLM policy, log every prompts and answers you make as a markdown file under `AI_Prompts\`.
- The detailed logging insturctions are as follows.
  - For a single chat under the project, make a corresponding file.
  - Each file contains "raw" prompt input and "raw" output that made by Agents.
    - declare which model is used to generate such output for every output.
  - Whenever user inputs prompt, update the file so that the file contains every "raw" prompt and outputs 
  - The corresponding markdown file should be exact copy of the chat.
  - Occasionally, the user could use Korean as a prompt, and you might be forced to answer in Korean as well. In those cases, make a copy that translates those Korean promps into english.
    - Ensure that other english prompts are intact, and the translation should be as correct as possible.
  - Storing every output means you should store figure/image that I or you used in the subdirectory of `AI_Prompts\`
    - use `AI_Prompts\images`
- When storing prompts and outputs, DO NOT MODIFY. Store every prompt input and output as it is.
- It must be the EXACT COPY of the chat that the user sees.

## Output 
- Whenever user asks to modify file, you first give the detailed plan. It would be great if you use flow diagrams.
- The plan must include
  - which file you are going to add
  - why you choose to add/delete/modify such files
  - (for code base) hierarchy/dependency flow diagram

## Code
- The code directory is `Numerics\`
- The user prioritizes human redability in terms of coding. Specifically,
  1. Each class must be under 200~300 lines. 
  2. The user does not prefer to use myopic/unconventional methods in numpy.
    - `np._r` could be example.
    - If these functionalities are required, then realize those functionalities using straightforward prompts.
    - Except for rare cases, do not concatenate multiple for loops in list comprehension. e.g. `[ x for y in j for j in x for x in ...]`,
  3. The variable name should be explicit; it should not obfuscate what it does. Even though it becomes long, be explicit.
  4. If same functionalities are repeated, or if wrapping up some complicated lines could elucidate what it acually does in function/class, then do it.
    - But do not always wrap it up. 

## LaTeX
- The LaTeX docs are stored in `LaTex docs\`. 
- Do not modify these files unless the user allows it.
- The modification SHOULD ONLY BE
  - correcting minor grammatical error
  - formating as user directed
- When correcting minor grammatical error, do not distort the sentence.
  - only correct grammars or misused expressions.
  - When chaning formatting, always give how you would resturcture the paragraphs. Note that you should not change single sentence while you reformat the writings.  