using UnityEngine;
using System.Collections.Generic;
using System.Linq;
using System;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using static TorchSharp.torch.nn.utils.rnn;

public class PPOAgent : MonoBehaviour
{
    [Header("Agent Options")]
    public int stateSize = 4;
    public int[] actionSizes = { 2 };
    public PPOAgentOptions myOptions = new PPOAgentOptions();

    private PPOActorNet actorNet;
    private PPOCriticNet criticNet;
    private torch.optim.OptimizerHelper actorOptimizer;
    private torch.optim.OptimizerHelper criticOptimizer;
    private torch.optim.lr_scheduler.LRScheduler actorLrScheduler;
    private torch.optim.lr_scheduler.LRScheduler criticLrScheduler;
    private ReplayMemory<float[]> Memory;
    private Device myDevice;

    private class Transition<TState>
    {
        public TState state;
        public int[] discreteActions;
        public float reward;
        public TState nextState;
        public Transition<TState> nextTransition;
        public Transition<TState> previousTransition;

        public Transition(TState state, int[] discreteActions, float reward, TState nextState, Transition<TState> nextTransition, Transition<TState> previousTransition)
        {
            this.state = state;
            this.discreteActions = discreteActions;
            this.reward = reward;
            this.nextState = nextState;
            this.nextTransition = nextTransition;
            this.previousTransition = previousTransition;
        }
    }

    private class ReplayMemory<TState>
    {
        private int capacity;
        private List<Transition<TState>> memory;
        private readonly System.Random random = new System.Random();

        public int Length => memory.Count;
        public int NumEpisodes
        {
            get
            {
                return memory.Count(x => x.nextState == null);
            }
        }

        public ReplayMemory(int capacity)
        {
            this.capacity = capacity;
            memory = new List<Transition<TState>>(capacity);
        }

        public void Push(Transition<TState> transition)
        {
            if (memory.Count >= capacity)
            {
                memory.RemoveAt(0);
            }
            memory.Add(transition);
        }

        public IList<Transition<TState>> SampleEntireMemory()
        {
            return memory;
        }

        public void ClearMemory()
        {
            memory.Clear();
        }
    }

    private abstract class PPOActorNet : Module<Tensor, Tensor>
    {
        public PPOActorNet(string name) : base(name)
        {
        }

        public override abstract Tensor forward(Tensor x);
        public abstract (Tensor, Tensor, Tensor) forward(Tensor x, Tensor? state, Tensor? state2);
        public abstract Tensor forward(PackedSequence x);

        public static long[] GetIndices(long length)
        {
            if (length < 0)
                throw new ArgumentOutOfRangeException(nameof(length), "Length must be non-negative.");

            long[] indices = new long[length];
            for (int i = 0; i < length; i++)
            {
                indices[i] = i;
            }
            return indices;
        }

        public Tensor get_log_prob<StateTensor>(StateTensor states, Tensor actions, int discreteActions, int contActions)
        {
            Tensor logits;
            switch (states)
            {
                case Tensor state:
                    logits = forward(state);
                    break;
                case PackedSequence state:
                    logits = forward(state);
                    break;
                default:
                    throw new ArgumentException("Invalid state type");
            }

            var discreteLogProbs = new List<Tensor>();
            var continuousLogProbs = new List<Tensor>();

            for (int i = 0; i < discreteActions; i++)
            {
                using (var actionLogits = logits.select(1, i))
                using (var actionTaken = actions.select(1, i).to(ScalarType.Int64).unsqueeze(-1))
                {
                    var res = torch.nn.functional.log_softmax(actionLogits, dim: 1).gather(dim: 1, index: actionTaken);
                    discreteLogProbs.Add(res);
                }
            }

            using (var combinedLogProbs = torch.cat(discreteLogProbs.Concat(continuousLogProbs).ToArray(), dim: 1))
            {
                var res = combinedLogProbs.squeeze();
                return res;
            }
        }

        public (Tensor logprobs, Tensor entropy) get_log_prob_entropy<StateTensor>(StateTensor states, Tensor actions, int discreteActions)
        {
            Tensor logits;
            switch (states)
            {
                case Tensor state:
                    logits = forward(state);
                    break;
                case PackedSequence state:
                    logits = forward(state);
                    break;
                default:
                    throw new ArgumentException("Invalid state type");
            }

            var discreteLogProbs = new List<Tensor>();
            var discreteEntropies = new List<Tensor>();

            for (int i = 0; i < discreteActions; i++)
            {
                using (var actionLogits = logits.select(1, i))
                using (var actionProbs = torch.nn.functional.softmax(actionLogits, dim: 1))
                using (var actionTaken = actions.select(1, i).to(ScalarType.Int64).unsqueeze(-1))
                {
                    discreteLogProbs.Add(torch.log(actionProbs + 1e-10).gather(dim: 1, index: actionTaken));
                    discreteEntropies.Add(-(actionProbs * torch.log(actionProbs + 1e-10)).sum(1, keepdim: true));
                }
            }

            using (var combinedLogProbs = torch.cat(discreteLogProbs.ToArray(), dim: 1))
            using (var combinedEntropies = torch.cat(discreteEntropies.ToArray(), dim: 1))
            {
                var logProbs = combinedLogProbs.squeeze();
                var totalEntropy = combinedEntropies.mean(new long[] { 1 }, true);
                return (logProbs, totalEntropy);
            }
        }
    }

    private class PPOActorNet1D : PPOActorNet
    {
        private readonly ModuleList<Module<Tensor, Tensor>> fcModules = new();
        private readonly ModuleList<Module<Tensor, Tensor>> discreteHeads = new();
        private readonly int headSize = 1;

        public PPOActorNet1D(string name, long inputs, int width, int[] discreteActions, int depth = 3) : base(name)
        {
            if (depth < 1) throw new ArgumentOutOfRangeException("Depth must be 1 or greater.");

            this.headSize = discreteActions.Count() > 0 ? discreteActions[0] : 1;

            fcModules.Add(Linear(inputs, width));

            for (int i = 1; i < depth; i++)
            {
                fcModules.Add(Linear(width, width));
            }

            foreach (var actionSize in discreteActions)
            {
                discreteHeads.Add(Linear(width, actionSize));
            }

            RegisterComponents();
        }

        private Tensor ApplyHeads(Tensor x)
        {
            var outputs = new List<Tensor>();

            foreach (var head in discreteHeads)
            {
                outputs.Add(functional.softmax(head.forward(x), 1));
            }

            var result = stack(outputs.ToArray(), dim: 1);
            return result;
        }


        public override Tensor forward(Tensor x)
        {
            if (x.dim() == 1)
            {
                x = x.unsqueeze(0);
            }

            x = functional.tanh(fcModules.First().forward(x));

            foreach (var module in fcModules.Skip(1))
            {
                x = functional.tanh(module.forward(x));
            }

            var result = ApplyHeads(x);
            return result;
        }

        public override (Tensor, Tensor, Tensor) forward(Tensor x, Tensor? state, Tensor? state2)
        {
            throw new NotImplementedException();
        }

        public override Tensor forward(PackedSequence x)
        {
            throw new NotImplementedException();
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                foreach (var module in fcModules)
                {
                    module.Dispose();
                }

                foreach (var head in discreteHeads)
                {
                    head.Dispose();
                }
                ClearModules();
            }

            base.Dispose(disposing);
        }
    }

    private abstract class PPOCriticNet : Module<Tensor, Tensor>
    {
        public PPOCriticNet(string name) : base(name)
        {
        }

        public override abstract Tensor forward(Tensor x);

        public abstract Tensor forward(PackedSequence x);
    }

    private class PPOCriticNet1D : PPOCriticNet
    {
        private readonly ModuleList<Module<Tensor, Tensor>> fcModules = new();
        private readonly Module<Tensor, Tensor> head;

        public PPOCriticNet1D(string name, long inputs, int width, int depth = 3) : base(name)
        {
            if (depth < 1) throw new ArgumentOutOfRangeException("Depth must be 1 or greater.");

            fcModules.Add(Linear(inputs, width));

            for (int i = 1; i < depth; i++)
            {
                fcModules.Add(Linear(width, width));
            }

            head = Linear(width, 1);

            RegisterComponents();
        }

        public override Tensor forward(Tensor x)
        {
            if (x.dim() == 1)
            {
                x = x.unsqueeze(0);
            }

            x = functional.tanh(fcModules.First().forward(x));

            foreach (var module in fcModules.Skip(1))
            {
                x = functional.tanh(module.forward(x));
            }

            var result = head.forward(x);
            return result;
        }

        public override Tensor forward(PackedSequence x)
        {
            throw new NotImplementedException();
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                foreach (var module in fcModules)
                {
                    module.Dispose();
                }
                head.Dispose();
            }

            base.Dispose(disposing);
        }
    }

    [System.Serializable]
    public class PPOAgentOptions
    {

        public float AdamBeta1 = 0.99f;
        public float AdamBeta2 = 0.99f;
        public float AdamEpsilon = 1e-8f;
        public float L2RegularizationWeight = 0.001f;
        public bool UseAdamAmsgrad = true;
        public int BatchSize = 16;
        public int MemorySize = 10000;
        public float Gamma = 0.99f;
        public float GaeLambda = 0.95f;
        public float LR = 1e-5f;
        public int Depth = 2;
        public int Width = 1024;
        public float ClipEpsilon = 0.2f;
        public float VClipRange = 0.2f;
        public float CValue = 0.5f;
        public int PPOEpochs = 2;
        public float ClipGradNorm = 0.5f;
        public float EntropyCoefficient = 0.1f;
        public bool UseRNN = false;
        public int MinibatchSize = 1;
    }

    private static class Utilities<T>
    {
        public static Tensor StateToTensor(T state, Device device)
        {
            switch (state)
            {
                case float[] stateArray:
                    return tensor(stateArray, device: device);
                case float[,] stateMatrix:
                    return tensor(stateMatrix, device: device);
                default:
                    throw new InvalidCastException("State must be either float[] or float[,]");
            }
        }

        public static Tensor StateBatchToTensor(T[] states, Device device)
        {
            if (states.Length == 0)
            {
                throw new ArgumentException("States array cannot be empty.");
            }

            if (states[0] is float[])
            {
                return HandleFloatArrayStates(states as float[][], device);
            }
            else if (states[0] is float[,])
            {
                return HandleFloatMatrixStates(states as float[][,], device);
            }
            else
            {
                throw new InvalidCastException("States must be arrays of either float[] or float[,].");
            }
        }

        public static Tensor HandleFloatArrayStates(float[][] states, Device device)
        {
            int totalSize = states.Length * states[0].Length;
            float[] batchData = new float[totalSize];
            int offset = 0;
            foreach (var state in states)
            {
                Buffer.BlockCopy(state, 0, batchData, offset * sizeof(float), state.Length * sizeof(float));
                offset += state.Length;
            }
            var batchShape = new long[] { states.Length, states[0].Length };
            return tensor(batchData, batchShape, device: device);
        }

        public static Tensor HandleFloatMatrixStates(float[][,] states, Device device)
        {

            int d1 = states[0].GetLength(0);
            int d2 = states[0].GetLength(1);
            float[] batchData = new float[states.Length * d1 * d2];
            int offset = 0;

            foreach (var matrix in states)
            {
                for (int i = 0; i < d1; i++)
                {
                    Buffer.BlockCopy(matrix, i * d2 * sizeof(float), batchData, offset, d2 * sizeof(float));
                    offset += d2 * sizeof(float);
                }
            }

            var batchShape = new long[] { states.Length, d1, d2 };
            var result = tensor(batchData, batchShape, device: device);
            return result;
        }

        public static float[] ExtractTensorData(Tensor tensor)
        {
            tensor = tensor.cpu();

            float[] data = new float[tensor.NumberOfElements];
            tensor.data<float>().CopyTo(data, 0);
            return data;
        }
    }


    // Start is called before the first frame update
    void Start()
    {
        myDevice = torch.device(torch.cuda.is_available() ? "cuda" : "cpu");

        actorNet = new PPOActorNet1D("actor", stateSize, myOptions.Width, actionSizes, myOptions.Depth);
        criticNet = new PPOCriticNet1D("critic", stateSize, myOptions.Width, myOptions.Depth);
        actorNet.to(myDevice);
        criticNet.to(myDevice);

        actorOptimizer = torch.optim.Adam(
            actorNet.parameters(),
            lr: myOptions.LR,
            beta1: myOptions.AdamBeta1, beta2: myOptions.AdamBeta2,
            eps: myOptions.AdamEpsilon,
            weight_decay: myOptions.L2RegularizationWeight,
            amsgrad: myOptions.UseAdamAmsgrad);

        criticOptimizer = torch.optim.Adam(
            criticNet.parameters(),
            lr: myOptions.LR,
            beta1: myOptions.AdamBeta1, beta2: myOptions.AdamBeta2,
            eps: myOptions.AdamEpsilon,
            weight_decay: myOptions.L2RegularizationWeight,
            amsgrad: myOptions.UseAdamAmsgrad);

        actorLrScheduler = torch.optim.lr_scheduler.impl.CyclicLR(actorOptimizer, myOptions.LR * 0.5f, myOptions.LR * 2f, step_size_up: 10, step_size_down: 10, cycle_momentum: false);
        criticLrScheduler = torch.optim.lr_scheduler.impl.CyclicLR(criticOptimizer, myOptions.LR * 0.5f, myOptions.LR * 2f, step_size_up: 10, step_size_down: 10, cycle_momentum: false);

        Memory = new ReplayMemory<float[]>(myOptions.MemorySize);
    }

    public void AddTransition(float[] state, int[] action, float reward, float[] nextState)
    {
        Memory.Push(new Transition<float[]>(state, action, reward, nextState, null, null));
    }

    public int[] SelectAction(float[] state, bool isTraining)
    {
        using (var scope = torch.no_grad())
        {
            Tensor stateTensor = Utilities<float[]>.StateToTensor(state, myDevice);
            var result = actorNet.forward(stateTensor);
            int[] actions = new int[actionSizes.Length];

            if (isTraining)
            {
                for (int j = 0; j < actionSizes.Length; j++)
                {
                    var actionProbs = result[0, j];
                    var actionSample = torch.multinomial(actionProbs, 1, true);
                    actions[j] = (int)actionSample.item<long>();
                }
            }
            else
            {
                for (int j = 0; j < actionSizes.Length; j++)
                {
                    var actionProbs = result[0, j];
                    var actionIndex = actionProbs.argmax();
                    actions[j] = (int)actionIndex.item<long>();
                }
            }

            return actions;
        }
    }

    [Header("Testing")]
    public bool runTest = false;
    private float[] lastState;
    private int[] lastAction;
    private int steps = 0;

    // Update is called once per frame
    void Update()
    {
        if (runTest)
        {
            if (lastState == null)
            {
                lastState = new float[stateSize];
                for (int i = 0; i < stateSize; i++)
                {
                    lastState[i] = UnityEngine.Random.Range(-1f, 1f);
                }
                lastAction = SelectAction(lastState, true);
            }

            // Generate a dummy state
            float[] state = new float[stateSize];
            for (int i = 0; i < stateSize; i++)
            {
                state[i] = UnityEngine.Random.Range(-1f, 1f);
            }

            // Generate a dummy reward
            float reward = UnityEngine.Random.Range(-1f, 1f);

            // Add the transition to the agent's memory
            AddTransition(lastState, lastAction, reward, state);

            lastState = state;
            lastAction = SelectAction(lastState, true);

            steps++;
            if (steps >= myOptions.BatchSize)
            {
                // Optimize the model
                OptimizeModel();
                steps = 0;
            }
        }
    }

    public unsafe void CreateTensorsFromTransitions<T>(Device device, IList<Transition<T>> transitions, out Tensor stateBatch, out Tensor actionBatch)
    {
        int length = transitions.Count;
        var fixedDiscreteActionSize = transitions[0].discreteActions.Length;

        // Pre-allocate arrays based on the known batch size
        T[] batchStates = new T[length];
        int[,] batchDiscreteActions = new int[length, fixedDiscreteActionSize];

        for (int i = 0; i < length; i++)
        {
            var transition = transitions[i];
            batchStates[i] = transition.state;
            for (int j = 0; j < fixedDiscreteActionSize; j++)
            {
                batchDiscreteActions[i, j] = transition.discreteActions[j];
            }
        }

        stateBatch = Utilities<T>.StateBatchToTensor(batchStates, device);
        actionBatch = torch.tensor(batchDiscreteActions, torch.int64, device: device);
    }

    (Tensor, Tensor) DiscountedRewardsAndAdvantages<T>(IList<Transition<T>> transitions, Tensor values)
    {
        var batchSize = transitions.Count();

        if (batchSize == 1)
        {
            return (torch.tensor(transitions.First().reward).to(myDevice), torch.tensor(transitions.First().reward).to(myDevice));
        }

        float[] discountedRewards = new float[batchSize];
        float[] advantages = new float[batchSize];
        float[] valueArray = Utilities<T>.ExtractTensorData(values);

        var lastTransitions = transitions.ToArray()
            .Where(t => t.nextTransition == null)
            .Select(t => t)
            .ToList();

        foreach (var lastTransition in lastTransitions)
        {
            double discountedReward = 0;
            float runningAdd = 0;
            var currentTransition = lastTransition;
            int transitionIndex = transitions.IndexOf(currentTransition);

            while (currentTransition != null)
            {
                discountedReward = currentTransition.reward + myOptions.Gamma * discountedReward;
                discountedRewards[transitionIndex] = (float)discountedReward;

                float nextValue = currentTransition.nextTransition != null ? valueArray[transitionIndex + 1] : 0f;
                float tdError = currentTransition.reward + myOptions.Gamma * nextValue - valueArray[transitionIndex];
                runningAdd = tdError + myOptions.Gamma * myOptions.GaeLambda * runningAdd;
                advantages[transitionIndex] = runningAdd;

                currentTransition = currentTransition.previousTransition;
                if (currentTransition != null)
                    transitionIndex = transitions.IndexOf(currentTransition);
            }
        }

        Tensor discountedRewardsTensor = torch.tensor(discountedRewards).to(myDevice);
        Tensor advantagesTensor = torch.tensor(advantages).to(myDevice);
        advantagesTensor = (advantagesTensor - advantagesTensor.mean()) / (advantagesTensor.std() + 1e-10);

        return (discountedRewardsTensor, advantagesTensor);
    }


    void OptimizeModel()
    {
        if (Memory.NumEpisodes < myOptions.BatchSize)
            return;

        using (var scope = torch.NewDisposeScope())
        {
            var transitions = Memory.SampleEntireMemory();
            CreateTensorsFromTransitions(myDevice, transitions, out var stateBatch, out var actionBatch);

            using (var policyOld = actorNet.get_log_prob(stateBatch, actionBatch, actionSizes.Length, 0).detach())
            using (var valueOld = criticNet.forward(stateBatch).detach())
            {
                (var discountedRewards, var advantages) = DiscountedRewardsAndAdvantages(transitions, valueOld);

                if (policyOld.dim() > 1)
                {
                    advantages = advantages.unsqueeze(1);
                }

                long totalSize = stateBatch.shape[0];

                bool useMinibatching = myOptions.MinibatchSize > 1;
                if (useMinibatching && myOptions.MinibatchSize < totalSize)
                {
                    int minibatchSize = myOptions.MinibatchSize;

                    for (int epoch = 0; epoch < myOptions.PPOEpochs; epoch++)
                    {
                        var indices = torch.randperm(totalSize, dtype: torch.int64, device: myDevice);

                        for (long start = 0; start < totalSize; start += minibatchSize)
                        {
                            long end = Math.Min(start + minibatchSize, totalSize);
                            var mbIndices = indices.slice(0, start, end, 1);

                            using (var mbStates = stateBatch.index_select(0, mbIndices))
                            using (var mbActions = actionBatch.index_select(0, mbIndices))
                            using (var mbPolicyOld = policyOld.index_select(0, mbIndices))
                            using (var mbValueOld = valueOld.index_select(0, mbIndices))
                            using (var mbAdvantages = advantages.index_select(0, mbIndices))
                            using (var mbDiscountedRewards = discountedRewards.index_select(0, mbIndices))
                            {
                                // Actor update
                                using (var actorScope = torch.NewDisposeScope())
                                {
                                    (Tensor policy, Tensor entropy) = actorNet.get_log_prob_entropy(mbStates, mbActions, actionSizes.Length);
                                    using (var ratios = torch.exp(policy - mbPolicyOld))
                                    using (var surr1 = ratios * mbAdvantages)
                                    using (var surr2 = torch.clamp(ratios, 1.0f - myOptions.ClipEpsilon, 1.0f + myOptions.ClipEpsilon) * mbAdvantages)
                                    {
                                        var actorLoss = -torch.min(surr1, surr2).mean() - myOptions.EntropyCoefficient * entropy.mean();
                                        actorOptimizer.zero_grad();
                                        actorLoss.backward();
                                        torch.nn.utils.clip_grad_norm_(actorNet.parameters(), myOptions.ClipGradNorm);
                                        actorOptimizer.step();
                                    }
                                }

                                // Critic update
                                using (var criticScope = torch.NewDisposeScope())
                                {
                                    using (var values = criticNet.forward(mbStates))
                                    using (var valueClipped = mbValueOld + torch.clamp(values - mbValueOld, -myOptions.VClipRange, myOptions.VClipRange))
                                    using (var valueLoss1 = torch.pow(values - mbDiscountedRewards, 2))
                                    using (var valueLoss2 = torch.pow(valueClipped - mbDiscountedRewards, 2))
                                    {
                                        var criticLoss = myOptions.CValue * torch.max(valueLoss1, valueLoss2).mean();
                                        criticOptimizer.zero_grad();
                                        criticLoss.backward();
                                        torch.nn.utils.clip_grad_norm_(criticNet.parameters(), myOptions.ClipGradNorm);
                                        criticOptimizer.step();
                                    }
                                }
                            }
                        }
                    }
                }
                else
                {
                    // Use original full-batch processing
                    for (int i = 0; i < myOptions.PPOEpochs; i++)
                    {
                        using (var actorScope = torch.NewDisposeScope())
                        {
                            (Tensor policy, Tensor entropy) = actorNet.get_log_prob_entropy(stateBatch, actionBatch, actionSizes.Length);
                            using (var ratios = torch.exp(policy - policyOld))
                            using (var surr1 = ratios * advantages)
                            using (var surr2 = torch.clamp(ratios, 1.0f - myOptions.ClipEpsilon, 1.0f + myOptions.ClipEpsilon) * advantages)
                            {
                                var actorLoss = -torch.min(surr1, surr2).mean() - myOptions.EntropyCoefficient * entropy.mean();
                                actorOptimizer.zero_grad();
                                actorLoss.backward();
                                torch.nn.utils.clip_grad_norm_(actorNet.parameters(), myOptions.ClipGradNorm);
                                actorOptimizer.step();
                            }
                        }

                        using (var criticScope = torch.NewDisposeScope())
                        {
                            using (var values = criticNet.forward(stateBatch))
                            using (var valueClipped = valueOld + torch.clamp(values - valueOld, -myOptions.VClipRange, myOptions.VClipRange))
                            using (var valueLoss1 = torch.pow(values - discountedRewards, 2))
                            using (var valueLoss2 = torch.pow(valueClipped - discountedRewards, 2))
                            {
                                var criticLoss = myOptions.CValue * torch.max(valueLoss1, valueLoss2).mean();
                                criticOptimizer.zero_grad();
                                criticLoss.backward();
                                torch.nn.utils.clip_grad_norm_(criticNet.parameters(), myOptions.ClipGradNorm);
                                criticOptimizer.step();
                            }
                        }
                    }
                }
            }
        }

        actorLrScheduler.step();
        criticLrScheduler.step();

        Memory.ClearMemory();
    }
}
