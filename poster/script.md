# Poster script (about 5.5 minutes)

**1. Opening (20 s)**
Hi, I'm Thanh Dat Le. Large language models are accurate but expensive, and small ones are cheap but often wrong. My project asks: can a reinforcement learning agent learn, question by question, which model to use?

**2. Cascade and actions (50 s)** *(Method box)*
I use three Gemma models: small, medium and large. The agent works like a manager spending a budget on one question. STOP submits the majority answer so far. RETRY asks the same model again, up to two more times, to get a vote. ESCALATE moves up one model and pays more for a better answer. The agent also chooses which model to start at.

**3. Reward and lambda (45 s)** *(equation)*
The reward is one point for a correct answer, minus lambda times the money spent. Lambda is the exchange rate between accuracy and dollars. At lambda 10 cost barely matters, so the best strategy is the biggest model. At lambda 3000 one large call costs more than a correct answer is worth, so the agent has to stay cheap. I sweep lambda from 10 to 3000.

**4. Data and setup (40 s)** *(Setup box)*
I collected four answers per question and tier once, 21,600 in total, and the agent replays that cache, so there are no API calls during training. GSM8K and ARC are split 70/15/15. MMLU is held out completely as a transfer test. Each learned agent is trained five times and I report the mean and standard deviation, with no seed picking.

**5. The methods (70 s)** *(How the agents decide box)*
Take one example: the small model answers 12, then 7. The threshold rule is a fixed rule: the answers disagree, so escalate. LinUCB picks one model up front from the question embedding, using a linear score per model. Double DQN learns a score for each action and takes the highest. "Double" means one network picks the next action and a second scores it, which reduces overestimation. PPO learns action probabilities directly and nudges them toward actions that beat expectations, with a clipped update for stability. The oracle is not a method: it uses the answer key to pick the cheapest model that is right, so it is an upper bound.

**6. Results (75 s)** *(Table 1, Figure 1)*
This table is mean return on the test set; higher is better. Always-large is best at low lambda but collapses at high lambda. All three learned agents beat the threshold rule by a wide margin. The important finding is about the best fixed model. PPO converges to it: always the large model when cost is low, the medium model in between, which is why its standard deviation is zero at lambda 1000. The one place PPO clearly wins is lambda 3000, 0.390 against 0.340 for always-small. Double DQN and LinUCB land 0.02 to 0.04 below the best fixed model at low and mid lambda.

**7. Why they are so similar (30 s)**
The agents choose among the same three models and see the same weak signal: the question embedding says little about how hard a question is. So the limit is the information the agent gets, not the learning algorithm.

**8. Transfer and limits (50 s)** *(Figure 2, Conclusions)*
On MMLU, which the agents never saw, the routing PPO learned at lambda 3000 is 0.12 below always-small. The oracle is 0.03 to 0.16 above the agents. That gap is the value of knowing which questions are hard. Also, the test set is small, so differences under 0.02 are within statistical uncertainty, and the variation across runs does not include that.

**9. Closing (20 s)**
An agent can learn cost-aware routing and match the best fixed choice, and at high cost weight it beats it, but it does not transfer reliably, because the question alone says too little about difficulty. Thank you. I'm happy to take questions.

---

## Likely questions
- **Why did PPO get a standard deviation of 0.000?** At some cost settings all five runs converged to the same constant policy, always the large model or always the medium model, so they scored identically. It means the best single model was the best policy it found there.
- **Why Double DQN?** Plain DQN overestimates Q-values under noisy rewards. Double DQN lets the online network pick the action and the target network score it.
- **Why didn't RL beat the best fixed model more?** The question itself says little about how hard it is, and asking the same model again adds only about 0.5 to 1.5 points.
- **What is the oracle?** It reads the answer key and picks the cheapest tier that gets each question right. An upper bound, not a real policy.
- **Why does transfer fail?** The agents learn that medium is worth its price on GSM8K and ARC. On MMLU medium is only about 60% accurate, so the same choice isn't worth it.
- **Models used?** Gemma 3 1B, Gemma 3 4B and Gemma 4 26B-A4B. Costs are stand-in prices based on model size, not real billing.
