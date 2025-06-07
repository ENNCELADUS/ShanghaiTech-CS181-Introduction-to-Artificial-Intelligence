# Approximation Inference in Bayesian Networks: Key Concepts

## Overview

Approximation inference provides computational methods for estimating probabilities in Bayesian Networks when exact calculation becomes intractable due to network complexity. These methods trade precision for computational efficiency, making probabilistic inference feasible for large-scale problems.

## Core Concepts

### 1. Approximation Inference

**Definition**: A family of algorithms that estimate probabilities in Bayesian Networks using computational shortcuts rather than exact enumeration. These methods are employed when Variable Elimination and other exact methods become computationally prohibitive due to exponential time complexity.

**Key Principle**: Generate statistical estimates that converge to true probabilities as the number of samples approaches infinity, providing a practical trade-off between accuracy and computational resources.

**Example**: In a medical diagnosis network with hundreds of variables, exact inference might require examining 2^100 possible states, while approximation methods can provide reliable estimates using only thousands of samples.

### 2. Prior Sampling

**Definition**: The simplest sampling method for Bayesian Networks that generates complete joint assignments by sampling variables in topological order, starting from root nodes and proceeding to their descendants according to their conditional probability distributions.

**Algorithm**:
1. Order variables topologically (parents before children)
2. For each variable in order, sample from P(Xi | Parents(Xi))
3. Generate N complete samples to estimate any query

**Example**: In a Sprinkler Network with variables {Cloudy, Sprinkler, Rain, WetGrass}:
- Sample Cloudy: +c (probability 0.5)
- Sample Sprinkler given +c: -s (probability 0.9) 
- Sample Rain given +c: +r (probability 0.8)
- Sample WetGrass given -s, +r: +w (probability 0.9)
- Result: One sample (+c, -s, +r, +w)

**Limitation**: Inefficient for conditional probability queries P(X|E) as it generates many samples that don't match the evidence.

### 3. Rejection Sampling

**Definition**: An adaptation of Prior Sampling for conditional probability estimation that generates samples using Prior Sampling but only retains those consistent with the observed evidence, rejecting all others.

**Algorithm**:
1. Generate complete sample using Prior Sampling
2. Check if sample matches evidence E
3. If match: keep sample; if not: reject and generate new sample
4. Estimate P(X|E) from retained samples only

**Example**: To estimate P(Sprinkler | +rain, +wetgrass):
- Generate samples using Prior Sampling
- Keep only samples where Rain=true AND WetGrass=true
- From kept samples, count proportions of Sprinkler=true vs Sprinkler=false
- If evidence is rare (occurs in 1% of samples), 99% of computation is wasted

**Limitation**: Highly inefficient when evidence has low probability, as most generated samples are discarded.

### 4. Likelihood Weighting

**Definition**: An improved sampling method that addresses Rejection Sampling's inefficiency by fixing evidence variables to their observed values and weighting each sample by the probability of the evidence given the sample's other variable assignments.

**Algorithm**:
1. Initialize weight w = 1.0
2. For each variable Xi in topological order:
   - If Xi is evidence: set Xi to observed value, multiply w by P(xi | Parents(Xi))
   - If Xi is not evidence: sample Xi from P(Xi | Parents(Xi))
3. Each sample has weight w representing its likelihood

**Example**: For evidence S=+s, W=+w in Sprinkler Network:
- Sample C: +c, weight = 1.0
- Set S = +s (evidence), weight = 1.0 × P(+s|+c) = 1.0 × 0.1 = 0.1
- Sample R: -r, weight = 0.1
- Set W = +w (evidence), weight = 0.1 × P(+w|-s,-r) = 0.1 × 0.01 = 0.001
- Final weighted sample: (+c, +s, -r, +w) with weight 0.001

**Advantage**: Every sample contributes to the estimate, eliminating waste from rejection.

**Limitation**: Evidence only influences weights, not the sampling process itself, which can be problematic when evidence is "downstream" from query variables.

### 5. Gibbs Sampling

**Definition**: A Markov Chain Monte Carlo (MCMC) method that iteratively samples each non-evidence variable from its conditional distribution given the current values of all other variables (its Markov blanket), allowing the sample to evolve toward the target posterior distribution.

**Algorithm**:
1. Fix evidence variables to observed values
2. Initialize non-evidence variables randomly
3. Repeat for many iterations:
   - Select a non-evidence variable Xi
   - Resample Xi from P(Xi | markov_blanket(Xi))
   - Update the current sample
4. Collect samples after burn-in period

**Example**: For P(Sprinkler | +rain) in Sprinkler Network:
- Fix R = true (evidence)
- Initialize: C = +c, S = +s, W = +w
- Iteration 1: Resample S from P(S | +c, +r, +w) → S = -s
- Iteration 2: Resample C from P(C | -s, +r, +w) → C = -c  
- Iteration 3: Resample W from P(W | -s, +r) → W = -w
- Continue for thousands of iterations, collecting samples of S

**Advantages**: 
- Considers all evidence simultaneously
- Samples converge to true posterior distribution
- Handles complex evidence patterns effectively

**Key Insight**: Each variable is resampled considering its complete context (Markov blanket), ensuring the chain explores the correct probability space defined by all available evidence.

## Theoretical Foundation

All these methods are consistent estimators: as the number of samples N approaches infinity, the estimates converge to the true probabilities. The choice among methods depends on the specific network structure, evidence pattern, and computational constraints of the inference problem. 