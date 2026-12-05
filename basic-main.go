package main

import (
	"fmt"
	"math"
	"math/rand"
	"time"
)


func main() {
	startTime := time.Now()
	rand.Seed(42)

	// 1. DATASET: Tiny list of 25 names ('.' marks start and end of a name)
	dataset := []string{
		"emma", "olivia", "ava", "isabella", "sophia",
		"charlotte", "mia", "amelia", "harper", "evelyn",
		"liam", "noah", "oliver", "elijah", "james",
		"william", "benjamin", "lucas", "henry", "alexander",
		"maya", "aria", "leo", "mila", "nora",
	}

	// Build vocabulary: '.' (index 0) + 'a'-'z' (indices 1-26)
	vocabSize := 27
	charToIdx := map[rune]int{'.': 0}
	idxToChar := map[int]rune{0: '.'}
	for i := 0; i < 26; i++ {
		ch := rune('a' + i)
		charToIdx[ch] = i + 1
		idxToChar[i+1] = ch
	}

	// Prepare training pairs (input char -> next char)
	var inputs, targets []int
	for _, name := range dataset {
		word := "." + name + "."
		runes := []rune(word)
		for i := 0; i < len(runes)-1; i++ {
			inputs = append(inputs, charToIdx[runes[i]])
			targets = append(targets, charToIdx[runes[i+1]])
		}
	}

	// 2. INITIALIZE MODEL: 27x27 weight matrix (729 learnable parameters)
	weights := make([][]float64, vocabSize)
	for i := range weights {
		weights[i] = make([]float64, vocabSize)
		for j := range weights[i] {
			weights[i][j] = rand.NormFloat64() * 0.1
		}
	}

	// 3. TRAIN THE MODEL (10,000 epochs of Gradient Descent)
	learningRate := 0.5
	epochs := 10000
	n := float64(len(inputs))

	fmt.Println("--- Training Started ---")
	for epoch := 1; epoch <= epochs; epoch++ {
		totalLoss := 0.0

		// Initialize gradients to zero
		grads := make([][]float64, vocabSize)
		for i := range grads {
			grads[i] = make([]float64, vocabSize)
		}

		// Forward pass + Loss + Backward pass (Gradients)
		for k := 0; k < len(inputs); k++ {
			x := inputs[k]
			y := targets[k]

			// Softmax: convert raw weights into probabilities (0.0 to 1.0)
			probs := softmax(weights[x])

			// Cross-Entropy Loss: penalize wrong guesses
			totalLoss += -math.Log(probs[y] + 1e-9)

			// Calculate gradient for every output character
			for j := 0; j < vocabSize; j++ {
				grad := probs[j]
				if j == y {
					grad -= 1.0 // Nudge the true next letter's probability UP
				}
				grads[x][j] += grad / n
			}
		}

		// Update weights
		for i := 0; i < vocabSize; i++ {
			for j := 0; j < vocabSize; j++ {
				weights[i][j] -= learningRate * grads[i][j]
			}
		}

		if epoch%2000 == 0 || epoch == 1 {
			fmt.Printf("Epoch %5d | Loss: %.4f\n", epoch, totalLoss/n)
		}
	}

	fmt.Printf("--- Training Finished in %v ---\n\n", time.Since(startTime))

	// 4. GENERATE NEW NAMES (Inference)
	fmt.Println("Generated Names:")
	for i := 0; i < 5; i++ {
		curr := 0 // Start at '.'
		var generated []rune
		for {
			probs := softmax(weights[curr])
			next := sample(probs)
			if next == 0 || len(generated) > 15 {
				break
			}
			generated = append(generated, idxToChar[next])
			curr = next
		}
		fmt.Printf("%d. %s\n", i+1, string(generated))
	}
}

// softmax turns raw scores into probabilities that sum to 1.0
func softmax(logits []float64) []float64 {
	maxVal := logits[0]
	for _, v := range logits {
		if v > maxVal {
			maxVal = v
		}
	}
	exps := make([]float64, len(logits))
	sum := 0.0
	for i, v := range logits {
		exps[i] = math.Exp(v - maxVal)
		sum += exps[i]
	}
	for i := range exps {
		exps[i] /= sum
	}
	return exps
}

// sample randomly picks the next character weighted by its probability
func sample(probs []float64) int {
	r := rand.Float64()
	cum := 0.0
	for i, p := range probs {
		cum += p
		if r <= cum {
			return i
		}
	}
	return len(probs) - 1
}
