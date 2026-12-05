package main

import (
	"bufio"
	"fmt"
	"math"
	"math/rand"
	"os"
	"strings"
	"time"
)

const (
	vocabSize  = 27  // '.' + 'a'-'z'
	blockSize  = 5   // Look at 5 previous letters (up from 3)
	embedDim   = 16  // 16-dimensional letter embeddings (up from 10)
	hiddenSize = 128 // 128 hidden neurons (up from 64)
)

func main() {
	startTime := time.Now()
	rand.Seed(42)

	// 1. LOAD & CLEAN DATASET
	file, err := os.Open("names.txt")
	if err != nil {
		fmt.Println("Error: Place names.txt in the same folder as main.go")
		return
	}
	defer file.Close()

	charToIdx := map[rune]int{'.': 0}
	idxToChar := map[int]rune{0: '.'}
	for i := 0; i < 26; i++ {
		ch := rune('a' + i)
		charToIdx[ch] = i + 1
		idxToChar[i+1] = ch
	}

	var X [][blockSize]int
	var Y []int

	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		name := strings.ToLower(strings.TrimSpace(scanner.Text()))
		if name == "" {
			continue
		}
		var context [blockSize]int // Starts as {0, 0, 0, 0, 0}
		for _, ch := range name + "." {
			idx, ok := charToIdx[ch]
			if !ok {
				continue
			}
			X = append(X, context)
			Y = append(Y, idx)
			// Dynamic sliding window for any blockSize
			copy(context[:], context[1:])
			context[blockSize-1] = idx
		}
	}
	fmt.Printf("Loaded %d training examples (Context: %d chars)\n", len(X), blockSize)

	// 2. KAIMING INITIALIZATION (Prevents saturated tanh neurons)
	fanIn := float64(blockSize * embedDim)
	C := randMatrix(vocabSize, embedDim, 0.2)
	W1 := randMatrix(blockSize*embedDim, hiddenSize, (5.0/3.0)/math.Sqrt(fanIn))
	b1 := make([]float64, hiddenSize)
	W2 := randMatrix(hiddenSize, vocabSize, 0.05) // Small initial output weights = lower starting loss
	b2 := make([]float64, vocabSize)

	// 3. TRAIN WITH COSINE LEARNING RATE DECAY
	steps := 40000
	batchSize := 64
	runningLoss := 0.0
	logInterval := 5000

	fmt.Println("--- Training Optimized Neural Network ---")
	for step := 1; step <= steps; step++ {
		// Smooth Cosine Annealing from 0.1 down to 0.005
		progress := float64(step) / float64(steps)
		lr := 0.005 + 0.5*(0.1-0.005)*(1.0+math.Cos(math.Pi*progress))

		dC := zeroMatrix(vocabSize, embedDim)
		dW1 := zeroMatrix(blockSize*embedDim, hiddenSize)
		db1 := make([]float64, hiddenSize)
		dW2 := zeroMatrix(hiddenSize, vocabSize)
		db2 := make([]float64, vocabSize)

		batchLoss := 0.0

		for b := 0; b < batchSize; b++ {
			idx := rand.Intn(len(X))
			ctx := X[idx]
			target := Y[idx]

			// Forward Pass
			var emb [blockSize * embedDim]float64
			for pos := 0; pos < blockSize; pos++ {
				copy(emb[pos*embedDim:(pos+1)*embedDim], C[ctx[pos]])
			}

			var h [hiddenSize]float64
			for j := 0; j < hiddenSize; j++ {
				sum := b1[j]
				for i := 0; i < blockSize*embedDim; i++ {
					sum += emb[i] * W1[i][j]
				}
				h[j] = math.Tanh(sum)
			}

			var logits [vocabSize]float64
			for k := 0; k < vocabSize; k++ {
				sum := b2[k]
				for j := 0; j < hiddenSize; j++ {
					sum += h[j] * W2[j][k]
				}
				logits[k] = sum
			}
			probs := softmax(logits[:], 1.0)
			batchLoss += -math.Log(probs[target] + 1e-9)

			// Backward Pass
			var dLogits [vocabSize]float64
			for k := 0; k < vocabSize; k++ {
				dLogits[k] = probs[k]
				if k == target {
					dLogits[k] -= 1.0
				}
				db2[k] += dLogits[k] / float64(batchSize)
			}

			var dh [hiddenSize]float64
			for j := 0; j < hiddenSize; j++ {
				for k := 0; k < vocabSize; k++ {
					dW2[j][k] += (h[j] * dLogits[k]) / float64(batchSize)
					dh[j] += W2[j][k] * dLogits[k]
				}
			}

			var dEmb [blockSize * embedDim]float64
			for j := 0; j < hiddenSize; j++ {
				dhPre := dh[j] * (1.0 - h[j]*h[j])
				db1[j] += dhPre / float64(batchSize)
				for i := 0; i < blockSize*embedDim; i++ {
					dW1[i][j] += (emb[i] * dhPre) / float64(batchSize)
					dEmb[i] += W1[i][j] * dhPre
				}
			}

			for pos := 0; pos < blockSize; pos++ {
				for d := 0; d < embedDim; d++ {
					dC[ctx[pos]][d] += dEmb[pos*embedDim+d] / float64(batchSize)
				}
			}
		}

		updateMatrix(C, dC, lr)
		updateMatrix(W1, dW1, lr)
		updateMatrix(W2, dW2, lr)
		for j := 0; j < hiddenSize; j++ {
			b1[j] -= lr * db1[j]
		}
		for k := 0; k < vocabSize; k++ {
			b2[k] -= lr * db2[k]
		}

		runningLoss += batchLoss / float64(batchSize)
		if step%logInterval == 0 {
			fmt.Printf("Step %5d | Avg Loss: %.4f | LR: %.4f\n", step, runningLoss/float64(logInterval), lr)
			runningLoss = 0.0
		}
	}

	fmt.Printf("--- Finished in %v ---\n\nGenerated Names (Temperature 0.85):\n", time.Since(startTime))

	// 4. GENERATE WITH TEMPERATURE = 0.85
	temperature := 0.85
	for i := 0; i < 15; i++ {
		var ctx [blockSize]int
		var out []rune
		for {
			var emb [blockSize * embedDim]float64
			for pos := 0; pos < blockSize; pos++ {
				copy(emb[pos*embedDim:(pos+1)*embedDim], C[ctx[pos]])
			}
			var h [hiddenSize]float64
			for j := 0; j < hiddenSize; j++ {
				sum := b1[j]
				for k := 0; k < blockSize*embedDim; k++ {
					sum += emb[k] * W1[k][j]
				}
				h[j] = math.Tanh(sum)
			}
			var logits [vocabSize]float64
			for k := 0; k < vocabSize; k++ {
				sum := b2[k]
				for j := 0; j < hiddenSize; j++ {
					sum += h[j] * W2[j][k]
				}
				logits[k] = sum
			}
			next := sample(softmax(logits[:], temperature))
			if next == 0 || len(out) > 15 {
				break
			}
			out = append(out, idxToChar[next])
			copy(ctx[:], ctx[1:])
			ctx[blockSize-1] = next
		}
		fmt.Printf("%2d. %s\n", i+1, string(out))
	}
}

func randMatrix(rows, cols int, scale float64) [][]float64 {
	m := make([][]float64, rows)
	for i := range m {
		m[i] = make([]float64, cols)
		for j := range m[i] {
			m[i][j] = rand.NormFloat64() * scale
		}
	}
	return m
}

func zeroMatrix(rows, cols int) [][]float64 {
	m := make([][]float64, rows)
	for i := range m {
		m[i] = make([]float64, cols)
	}
	return m
}

func updateMatrix(w, dw [][]float64, lr float64) {
	for i := range w {
		for j := range w[i] {
			w[i][j] -= lr * dw[i][j]
		}
	}
}

// softmax now accepts temperature (lower = safer/cleaner, higher = wilder)
func softmax(logits []float64, temp float64) []float64 {
	maxVal := logits[0] / temp
	for _, v := range logits {
		if v/temp > maxVal {
			maxVal = v / temp
		}
	}
	exps := make([]float64, len(logits))
	sum := 0.0
	for i, v := range logits {
		exps[i] = math.Exp((v / temp) - maxVal)
		sum += exps[i]
	}
	for i := range exps {
		exps[i] /= sum
	}
	return exps
}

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
