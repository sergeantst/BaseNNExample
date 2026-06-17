#include "pch.h"

#ifndef PH_INF_LAYER_BASE_IMPL_CPP
#define PH_INF_LAYER_BASE_IMPL_CPP

#include "DLPH_LayerBase.h"


PHBaseLayer::PHBaseLayer()
{
	if(CoreAccess==nullptr)
	{
		CoreAccess = new CorePH;
	}

	if(ActModule==nullptr)
	{
		ActModule = new PH_ActivationModule;
	}

	if(LossFunction==nullptr)
	{
		LossFunction = new PHLossFunction;
	}
}

std::tuple<float, float> PHBaseLayer::CalculateLossFunction(const PHVector& TargetData, const PHVector& PredictedData,PH_LossFunctionTypes LossType) const
{
	std::tuple<float, float> ResultLoss;
	switch (LossType)
	{
	case LF_MSE:
		ResultLoss = std::make_tuple(LossFunction->MeanSquareError(PredictedData, TargetData), LossFunction->DerivativeMSE(PredictedData, TargetData));
		break;
	case LF_MAE:
		ResultLoss = std::make_tuple(LossFunction->MeanAbsoluteError(PredictedData, TargetData), LossFunction->DerivativeMAE(PredictedData, TargetData));
		break;
	case LF_BinaryEntropy:
		ResultLoss = std::make_tuple(LossFunction->BinaryCrossEntropy(PredictedData, TargetData), LossFunction->DerivativeBinaryCrossEntropy(PredictedData, TargetData));
		break;
	case LF_CategoryEntropy:
		ResultLoss = std::make_tuple(LossFunction->CategoryCrossEntropy(PredictedData, TargetData), LossFunction->DerivativeCategoryCrossEntropy(PredictedData, TargetData));
		break;
	}
	return ResultLoss;
}

PHVector PHBaseLayer::DerivativeOfActivationFunction(const PHVector& OutForwardProp, const PHVector& OutputNetwork,PH_ActivationFunctionTypes ActivationType) const
{
	switch (ActivationType)
	{
	case AF_Linear:
		return ActModule->DerivativeLinear(OutForwardProp);
		break;
	case AF_ReLU:
		return ActModule->DerivativeReLU(OutForwardProp);
		break;
	case AF_SiLU:
		return ActModule->Derivative_SiLU(OutForwardProp);
		break;
	case AF_Sigmoid:
		return ActModule->DerivativeSigmoid(OutForwardProp);
		break;
	case AF_Tanh:
		return ActModule->DerivativeTanh(OutForwardProp);
		break;
	case AF_GaussianDistribution:
		return ActModule->DerivativeGaussDistribution(OutForwardProp);
		break;
	case AF_Softmax:
		return ActModule->DerivativeSoftmaxPolicy(OutputNetwork);
		break;
	case AF_GumbelSoftmax:
		return ActModule->DerivativeGumbelSoftmax(OutputNetwork,MiddleStageGumbelSoftmax);
		break;
	}
	return {};
}


PHMatrix2D PHBaseLayer::ProximalTrustedRegionUpdate(const PHMatrix2D &OldValue,const PHMatrix2D &NewValue, float Offset)
{
	if(OldValue.TotalRows==NewValue.TotalRows && OldValue.TotalColumns==NewValue.TotalColumns)
	{
		PHMatrix2D ResultMatrix(OldValue.TotalRows, OldValue.TotalColumns);
		for(int r=0;r<OldValue.TotalRows;r++)
		{
			for(int c=0;c<OldValue.TotalColumns;c++)
			{
				const bool bIsLarger = NewValue.Matrix2D_Data[r][c] >((1.0 - Offset) * OldValue.Matrix2D_Data[r][c]);
				const bool bIsSmaller = NewValue.Matrix2D_Data[r][c] < ((1.0 + Offset) * OldValue.Matrix2D_Data[r][c]);
				if(bIsLarger && bIsSmaller)
				{
					ResultMatrix.Matrix2D_Data[r][c]= NewValue.Matrix2D_Data[r][c];
				} elif(bIsLarger && !bIsSmaller)
				{
					ResultMatrix.Matrix2D_Data[r][c] = (1.0f + Offset) * OldValue.Matrix2D_Data[r][c];
				} elif(!bIsLarger && bIsSmaller)
				{
					ResultMatrix.Matrix2D_Data[r][c] = (1.0f - Offset) * OldValue.Matrix2D_Data[r][c];
				}
			}
		}
		return ResultMatrix;
	}
	return {};
}

PHVector PHBaseLayer::ProximalTrustedRegionUpdate(const PHVector &OldValue,const PHVector &NewValue, float Offset)
{
	if (OldValue.size() == NewValue.size())
	{
		PHVector ResultVector(OldValue.size());
		for (int c = 0; c < OldValue.size(); c++)
		{
			const bool bIsLarger = NewValue[c] > ((1.0 - Offset) * OldValue[c]);
			const bool bIsSmaller = NewValue[c] < ((1.0 + Offset) * OldValue[c]);
			if (bIsLarger && bIsSmaller)
			{
				ResultVector[c] = NewValue[c];
			} elif(bIsLarger && !bIsSmaller)
			{
				ResultVector[c] = (1.0f + Offset) * OldValue[c];
			} elif(!bIsLarger && bIsSmaller)
			{
				ResultVector[c] = (1.0f - Offset) * OldValue[c];
			}
		}
		return ResultVector;
	}
	return {};
}


PH_FFN_Layer::PH_FFN_Layer()
{
	TotalLossError = 0;
}

PH_FFN_Layer::~PH_FFN_Layer()= default;


void PH_FFN_Layer::InitialIdentity(PH_ActivationFunctionTypes ActivationType, PH_GradientType TypeGradient,PH_LossFunctionTypes TypeLoss, const std::string& PathNameFiles, const std::string& NameOfAgent, const std::string& BlockNames, const std::string& NetworkNames, const int LayerIDNum)
{
	this->TypesActivation = ActivationType;
	this->GradientType = TypeGradient;
	this->TypeLossFunction = TypeLoss;
	this->PathNameFile = PathNameFiles;
	this->AgentName = NameOfAgent;
	this->BlockName = BlockNames;
	this->NetworkName = NetworkNames;
	this->LayerID = LayerIDNum;
	ParameterMemory.Init(PH_Architecture::DNN, PathNameFiles, NameOfAgent, BlockNames, NetworkNames, LayerIDNum);
}

void PH_FFN_Layer::Init_DataDistribution(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates)
{
	Weight.TotalColumns = OutputSizeNode;
	Weight.TotalRows = InputFeatureSizeNode;
	Weight.UpdateInitializeSize();
	if (TypesActivation == AF_Sigmoid || TypesActivation == AF_Tanh || TypesActivation == AF_Softmax || TypesActivation == AF_GaussianDistribution) {
		Weight = CoreAccess->GenXavierDistribution(InputFeatureSizeNode, OutputSizeNode, InputFeatureSizeNode, OutputSizeNode);
	} else
	{
		Weight = CoreAccess->GenHeDistribution(InputFeatureSizeNode, OutputSizeNode, InputFeatureSizeNode);
	}

	Bias.resize(OutputSizeNode);
	if (TypesActivation == AF_Sigmoid || TypesActivation == AF_Tanh || TypesActivation == AF_Softmax || TypesActivation == AF_GaussianDistribution) {
		Bias = CoreAccess->GenXavierDistribution(OutputSizeNode, InputFeatureSizeNode, OutputSizeNode);
	} else
	{
		Bias = CoreAccess->GenHeDistribution(OutputSizeNode, InputFeatureSizeNode);
	}

	this->InputNodes = InputFeatureSizeNode;
	this->OutputNodes = OutputSizeNode;
	this->BatchesSizeData = BatchSize;
	this->StepPerUpdate = NumStepsPerUpdates;

	momentum_.Init(InputFeatureSizeNode, OutputSizeNode);
	rms_prop_.Init(InputFeatureSizeNode, OutputSizeNode);
	InputDataVector.resize(InputFeatureSizeNode);
	AccumulateGradientLoss.resize(OutputSizeNode);
}

void PH_FFN_Layer::Init_DownloadParameterData(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates)
{
	this->InputNodes = InputFeatureSizeNode;
	this->OutputNodes = OutputSizeNode;
	this->BatchesSizeData = BatchSize;
	this->StepPerUpdate = NumStepsPerUpdates;
	Bias.resize(OutputSizeNode);

	Weight = std::get<0>(ParameterMemory.DownloadParameterForDNN(PathNameFile, AgentName, BlockName, NetworkName, LayerID));
	Bias = std::get<1>(ParameterMemory.DownloadParameterForDNN(PathNameFile, AgentName, BlockName, NetworkName, LayerID));

	momentum_.Init(InputFeatureSizeNode, OutputSizeNode);
	rms_prop_.Init(InputFeatureSizeNode, OutputSizeNode);
	InputDataVector.resize(InputFeatureSizeNode);
	AccumulateGradientLoss.resize(OutputSizeNode);
}


void PH_FFN_Layer::InputDataLayer(const PHVector& InputData)
{
	if (InputDataVector.size() == InputData.size()) {
		this->InputDataVector = InputData;
	}
}

PHVector PH_FFN_Layer::ForwardPass()
{
	const PHVector TempResult = CoreAccess->CalculateDotProduct(InputDataVector, Weight)+Bias;
	ResultOutNetwork = TempResult;
	switch (TypesActivation)
	{
	case AF_Linear:
		ResultForwardPropagation = TempResult;
		return TempResult;
		break;
	case AF_ReLU:
		ResultForwardPropagation = ActModule->ReLU_ActivationFunction(TempResult);
		return ActModule->ReLU_ActivationFunction(TempResult);
		break;
	case AF_SiLU:
		ResultForwardPropagation = ActModule->SiLU_ActivationFunction(TempResult);
		return ActModule->SiLU_ActivationFunction(TempResult);
		break;
	case AF_Sigmoid:
		ResultForwardPropagation = ActModule->SigmoidActivationFunction(TempResult);
		return ActModule->SigmoidActivationFunction(TempResult);
		break;
	case AF_Tanh:
		ResultForwardPropagation = ActModule->TanhActivationFunction(TempResult);
		return ActModule->TanhActivationFunction(TempResult);
		break;
	case AF_GaussianDistribution:
		ResultForwardPropagation = ActModule->GaussDistributionActivationFunction(TempResult);
		return ActModule->GaussDistributionActivationFunction(TempResult);
		break;
	case AF_Softmax:
		ResultForwardPropagation = ActModule->SoftmaxActivationFunction(TempResult);
		return ActModule->SoftmaxActivationFunction(TempResult);
		break;
	case AF_GumbelSoftmax:
		ResultForwardPropagation = ActModule->GumbelSoftmaxActivationFunction(TempResult,MiddleStageGumbelSoftmax);
		return ActModule->GumbelSoftmaxActivationFunction(TempResult,MiddleStageGumbelSoftmax);
		break;
	}
	return ResultForwardPropagation;
}


void PH_FFN_Layer::Momentum::Init(int InputNodeSize, int OutputNodeSize)
{
	WeightMomentum.TotalRows = InputNodeSize;
	WeightMomentum.TotalColumns = OutputNodeSize;
	WeightMomentum.UpdateInitializeSize();
	WeightMomentum.SetAllElementWithValue(0.0f);

	BiasMomentum.resize(OutputNodeSize);
	BiasMomentum.SetAllDataWith(0.0f);
}

void PH_FFN_Layer::RMSProp::Init(int InputNodeSize, int OutputNodeSize)
{
	//IxN
	WeightRMS.TotalRows = InputNodeSize;
	WeightRMS.TotalColumns = OutputNodeSize;
	WeightRMS.UpdateInitializeSize();
	WeightRMS.SetAllElementWithValue(0.0f);

	WeightRMS_Epsilon.TotalRows = InputNodeSize;
	WeightRMS_Epsilon.TotalColumns = OutputNodeSize;
	WeightRMS_Epsilon.UpdateInitializeSize();
	WeightRMS_Epsilon.SetAllElementWithValue(EPSILON);

	//N data
	BiasRMS.resize(OutputNodeSize);
	BiasRMS.SetAllDataWith(0.0f);

	BiasRMS_Epsilon.resize(OutputNodeSize);
	BiasRMS_Epsilon.SetAllDataWith(EPSILON);
}

void PH_FFN_Layer::BackwardPass(float LearningRate)
{
	if (GradientType == GradAscent) {
		Weight = ProximalTrustedRegionUpdate(Weight, CoreAccess->MatrixAddMatrix(Weight, CoreAccess->MatrixMultiplyWithNumber(CoreAccess->CalculateDotVectorOuter(InputDataVector, DeltaLossLayer), LearningRate)));
		Bias = ProximalTrustedRegionUpdate(Bias, Bias + (DeltaLossLayer * LearningRate));
	}
	else
	{
		momentum_.WeightMomentum = (momentum_.WeightMomentum * BETA1_LEARNING_RATE) + (CoreAccess->CalculateDotVectorOuter(InputDataVector, DeltaLossLayer) * (1.0f - BETA1_LEARNING_RATE));
		rms_prop_.WeightRMS = (rms_prop_.WeightRMS * BETA2_LEARNING_RATE) + ((CoreAccess->CalculateDotVectorOuter(InputDataVector, DeltaLossLayer)^2) * (1.0f - BETA2_LEARNING_RATE));
		const PHMatrix2D DivisorWeight = momentum_.WeightMomentum / (1.0f - BETA1_LEARNING_RATE);
		const PHMatrix2D DividerWeight = ((rms_prop_.WeightRMS / (1.0f - BETA2_LEARNING_RATE))^0.5f)+rms_prop_.WeightRMS_Epsilon;
		Weight = ProximalTrustedRegionUpdate(Weight, CoreAccess->MatrixSubtractMatrix(Weight, CoreAccess->MatrixMultiplyWithNumber((DivisorWeight/DividerWeight), LearningRate)));


		momentum_.BiasMomentum = (momentum_.BiasMomentum * BETA1_LEARNING_RATE) + (DeltaLossLayer * (1.0f - BETA1_LEARNING_RATE));
		rms_prop_.BiasRMS = (rms_prop_.BiasRMS * BETA2_LEARNING_RATE) + ((DeltaLossLayer ^ 2) * (1.0f - BETA2_LEARNING_RATE));
		const PHVector DivisorBias = momentum_.BiasMomentum / (1.0f - BETA1_LEARNING_RATE);
		const PHVector DividerBias = ((rms_prop_.BiasRMS / (1.0f - BETA2_LEARNING_RATE)) ^ 0.5f) + rms_prop_.BiasRMS_Epsilon;
		Bias = ProximalTrustedRegionUpdate(Bias, Bias - ((DivisorBias/DividerBias) * LearningRate));
	}
}

void PH_FFN_Layer::GradientLoss(const PHVector& Target, float LearningRate,bool bIsOutputLayer)
{
	CounterCallGradient += 1;

	//OUTPUT LAYER HAVE DIFFERENT CALCULATION ERROR GRADIENT
	if(bIsOutputLayer)
	{
		const std::tuple<float, float> Loss = CalculateLossFunction(Target, ResultForwardPropagation, TypeLossFunction);
		TotalLossError += std::get<0>(Loss);
		AccumulateGradientLoss = AccumulateGradientLoss + DerivativeOfActivationFunction(ResultForwardPropagation,ResultOutNetwork, TypesActivation) * std::get<1>(Loss);
	}

	//CHECK IF CURRENT STEP READY FOR UPDATE PARAMETER
	if (CounterCallGradient >= (StepPerUpdate*BatchesSizeData))
	{
		if(bIsOutputLayer)
		{
			DeltaLossLayer = AccumulateGradientLoss / static_cast<float>(StepPerUpdate*BatchesSizeData);
			BackwardPass(LearningRate);
		} else
		{
			const std::tuple<float, float> Loss = CalculateLossFunction(Target, ResultForwardPropagation, TypeLossFunction);
			TotalLossError = std::get<0>(Loss);
			DeltaLossLayer = DerivativeOfActivationFunction(ResultForwardPropagation,ResultOutNetwork,TypesActivation) * std::get<1>(Loss);
			BackwardPass(LearningRate);
		}
		TotalLossError = 0.0f;
		AccumulateGradientLoss.SetAllDataWith(0.0f);
		CounterCallGradient = 0;
	}
}

PHVector PH_FFN_Layer::CalculateLossRespectToInput()
{
	return (CoreAccess->CalculateDotProduct(DeltaLossLayer, CoreAccess->TransposeMatrix2D(Weight)));
}

void PH_FFN_Layer::LoadBackupParameterData()
{
	Weight = std::get<0>(ParameterMemory.DownloadParameterForDNN(PathNameFile, AgentName, BlockName, NetworkName, LayerID));
	Bias = std::get<1>(ParameterMemory.DownloadParameterForDNN(PathNameFile, AgentName, BlockName, NetworkName, LayerID));
}


/*
 *
 *
 *
 *
 *
 */


PH_LSTM_Layer::PH_LSTM_Layer()
{
	TotalLossError = 0;
}

void PH_LSTM_Layer::LoadBackupParameterData()
{
	HiddenWeight = ConvertVectorToArray<NUMBER_GATE_LSTM>(std::get<0>(ParameterMemory.DownloadParameter(PathNameFile, AgentName, BlockName, NetworkName, LayerID)));
	InputWeight = ConvertVectorToArray<NUMBER_GATE_LSTM>(std::get<1>(ParameterMemory.DownloadParameter(PathNameFile, AgentName, BlockName, NetworkName, LayerID)));
	Biases = ConvertVectorToArray<NUMBER_GATE_LSTM>(std::get<2>(ParameterMemory.DownloadParameter(PathNameFile, AgentName, BlockName, NetworkName, LayerID)));
}

void PH_LSTM_Layer::InitialIdentity(PH_ActivationFunctionTypes TypeActivation, PH_GradientType TypeGradient, PH_LossFunctionTypes TypeLoss, const std::string& PathNameFiles, const std::string& NameAgent, const std::string& BlockNames, const std::string& NetworkNames, const int LayerIDNum)
{
	this->TypesActivation = TypeActivation;
	this->GradientType = TypeGradient;
	this->TypeLossFunction = TypeLoss;
	this->PathNameFile = PathNameFiles;
	this->AgentName = NameAgent;
	this->BlockName = BlockNames;
	this->NetworkName = NetworkNames;
	this->LayerID = LayerIDNum;
	ParameterMemory.Init(PH_Architecture::LongShortTerm, PathNameFiles, NameAgent, BlockNames, NetworkNames, LayerIDNum);
}

void PH_LSTM_Layer::Init_DataDistribution(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates)
{
	this->InputNodes = InputFeatureSizeNode;
	this->OutputNodes = OutputSizeNode;
	this->BatchesSizeData = BatchSize;
	this->StepPerUpdate = NumStepsPerUpdates;

	for (int i = 0; i < NUMBER_GATE_LSTM; i++)
	{
		InputWeight[i].TotalRows = InputFeatureSizeNode;
		InputWeight[i].TotalColumns = OutputSizeNode;
		InputWeight[i].UpdateInitializeSize();
		if (TypesActivation == AF_Sigmoid || TypesActivation == AF_Tanh || TypesActivation == AF_Softmax || TypesActivation == AF_GaussianDistribution) {
			InputWeight[i] = CoreAccess->GenXavierDistribution(InputFeatureSizeNode, OutputSizeNode, InputFeatureSizeNode, OutputSizeNode);
		} else
		{
			InputWeight[i] = CoreAccess->GenHeDistribution(InputFeatureSizeNode, OutputSizeNode, InputFeatureSizeNode);
		}

		HiddenWeight[i].TotalRows = OutputSizeNode;
		HiddenWeight[i].TotalColumns = OutputSizeNode;
		HiddenWeight[i].UpdateInitializeSize();
		if (TypesActivation == AF_Sigmoid || TypesActivation == AF_Tanh || TypesActivation == AF_Softmax || TypesActivation == AF_GaussianDistribution) {
			HiddenWeight[i] = CoreAccess->GenXavierDistribution(OutputSizeNode, OutputSizeNode, InputFeatureSizeNode, OutputSizeNode);
		} else
		{
			HiddenWeight[i] = CoreAccess->GenHeDistribution(OutputSizeNode, OutputSizeNode, InputFeatureSizeNode);
		}

		Biases[i].resize(OutputSizeNode);
		if (TypesActivation == AF_Sigmoid || TypesActivation == AF_Tanh || TypesActivation == AF_Softmax || TypesActivation == AF_GaussianDistribution) {
			Biases[i] = CoreAccess->GenXavierDistribution(OutputSizeNode, InputFeatureSizeNode, OutputSizeNode);
		} else
		{
			Biases[i] = CoreAccess->GenHeDistribution(OutputSizeNode, InputFeatureSizeNode);
		}
	}
	LongTermDataVector.resize(OutputSizeNode);
	LongTermDataVector.SetAllDataWith(0);

	ShortTermDataVector.resize(OutputSizeNode);
	ShortTermDataVector.SetAllDataWith(0);

	InputDataVector.resize(InputFeatureSizeNode);
	AccumulateGradientLoss.resize(OutputSizeNode);
}

void PH_LSTM_Layer::Init_DownloadParameterData(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates)
{
	this->InputNodes = InputFeatureSizeNode;
	this->OutputNodes = OutputSizeNode;
	this->BatchesSizeData = BatchSize;
	this->StepPerUpdate = NumStepsPerUpdates;
	for (int i = 0; i < NUMBER_GATE_LSTM; i++)
	{
		Biases[i].resize(OutputSizeNode);
	}
	HiddenWeight = ConvertVectorToArray<NUMBER_GATE_LSTM>(std::get<0>(ParameterMemory.DownloadParameter(PathNameFile, AgentName, BlockName, NetworkName, LayerID)));
	InputWeight = ConvertVectorToArray<NUMBER_GATE_LSTM>(std::get<1>(ParameterMemory.DownloadParameter(PathNameFile, AgentName, BlockName, NetworkName, LayerID)));
	Biases = ConvertVectorToArray<NUMBER_GATE_LSTM>(std::get<2>(ParameterMemory.DownloadParameter(PathNameFile, AgentName, BlockName, NetworkName, LayerID)));

	LongTermDataVector.resize(OutputSizeNode);
	LongTermDataVector.SetAllDataWith(0);

	ShortTermDataVector.resize(OutputSizeNode);
	ShortTermDataVector.SetAllDataWith(0);

	InputDataVector.resize(InputFeatureSizeNode);
	AccumulateGradientLoss.resize(OutputSizeNode);
}

void PH_LSTM_Layer::InputDataLayer(const PHVector& InputData)
{
	if (InputData.size() > 0 && InputData.size()==InputDataVector.size())
	{
		this->InputDataVector = InputData;
	}
}

void PH_LSTM_Layer::InputDataLayer(const PHVector& InputData, const PHVector& LongTermData,const PHVector& ShortTermData)
{
	if (InputData.size() == InputDataVector.size())
	{
		this->InputDataVector = InputData;
	}

	if (LongTermData.size()==LongTermDataVector.size())
	{
		this->LongTermDataVector = LongTermData;
	} else
	{
		this->LongTermDataVector = CoreAccess->ReconstructVector(LongTermData, LongTermDataVector.size());
	}
		
	if (ShortTermData.size() == ShortTermDataVector.size())
	{
		this->ShortTermDataVector = ShortTermData;
	} else
	{
		this->ShortTermDataVector = CoreAccess->ReconstructVector(ShortTermData, ShortTermDataVector.size());
	}
}

PHVector PH_LSTM_Layer::ForwardPass()
{
	ResultOutNetwork = CalculateCurrentHiddenState();
	switch (TypesActivation)
	{
	case AF_Linear:
		ResultForwardPropagation = CalculateCurrentHiddenState();
		return CalculateCurrentHiddenState();;
		break;
	case AF_ReLU:
		ResultForwardPropagation = ActModule->ReLU_ActivationFunction(CalculateCurrentHiddenState());
		return ActModule->ReLU_ActivationFunction(CalculateCurrentHiddenState());
		break;
	case AF_SiLU:
		ResultForwardPropagation = ActModule->SiLU_ActivationFunction(CalculateCurrentHiddenState());
		return ActModule->SiLU_ActivationFunction(CalculateCurrentHiddenState());
		break;
	case AF_Sigmoid:
		ResultForwardPropagation = ActModule->SigmoidActivationFunction(CalculateCurrentHiddenState());
		return ActModule->SigmoidActivationFunction(CalculateCurrentHiddenState());
		break;
	case AF_Tanh:
		ResultForwardPropagation = ActModule->TanhActivationFunction(CalculateCurrentHiddenState());
		return ActModule->TanhActivationFunction(CalculateCurrentHiddenState());
		break;
	case AF_GaussianDistribution:
		ResultForwardPropagation = ActModule->GaussDistributionActivationFunction(CalculateCurrentHiddenState());
		return ActModule->GaussDistributionActivationFunction(CalculateCurrentHiddenState());
		break;
	case AF_Softmax:
		ResultForwardPropagation = ActModule->SoftmaxActivationFunction(CalculateCurrentHiddenState());
		return ActModule->SoftmaxActivationFunction(CalculateCurrentHiddenState());
		break;
	case AF_GumbelSoftmax:
		ResultForwardPropagation = ActModule->GumbelSoftmaxActivationFunction(CalculateCurrentHiddenState(),MiddleStageGumbelSoftmax);
		return ActModule->GumbelSoftmaxActivationFunction(CalculateCurrentHiddenState(),MiddleStageGumbelSoftmax);
		break;
	}
	return {};
}

void PH_LSTM_Layer::GradientLoss(const PHVector& TargetData, const PHVector& TargetCellState, float LearningRate,bool bIsOutputLayer)
{
	CounterCallGradient += 1;
	this->AdaptLearningRate = LearningRate;

	//Setup target data based on data size. Reconstruct it if not same
	PHVector TargetDataResult;
	if (TargetData.size() == OutputNodes)
	{
		TargetDataResult = TargetData;
	}
	else
	{
		TargetDataResult = CoreAccess->ReconstructVector(TargetData, OutputNodes);
	}

	//Setup backward hidden state based on data size. Reconstruct if data size not same
	if (TargetCellState.size() == LongTermDataVector.size()) {
		this->BackwardCellState = TargetCellState;
	}
	else
	{
		this->BackwardCellState = CoreAccess->ReconstructVector(TargetCellState, LongTermDataVector.size());
	}

	//OUTPUT LAYER HAVE DIFFERENT CALCULATION ERROR GRADIENT
	if (bIsOutputLayer)
	{
		const std::tuple<float, float> Loss = CalculateLossFunction(TargetDataResult, ResultForwardPropagation, TypeLossFunction);
		TotalLossError += std::get<0>(Loss);
		AccumulateGradientLoss = AccumulateGradientLoss + DerivativeOfActivationFunction(ResultForwardPropagation,ResultOutNetwork,TypesActivation) * std::get<1>(Loss);
	}

	if (CounterCallGradient >= (StepPerUpdate*BatchesSizeData)) {
		if (bIsOutputLayer)
		{
			DeltaLossLayer = AccumulateGradientLoss / static_cast<float>(StepPerUpdate*BatchesSizeData);
			BackwardPass(LearningRate);
		} else
		{
			const std::tuple<float, float> Loss = CalculateLossFunction(TargetDataResult, ResultForwardPropagation, TypeLossFunction);
			TotalLossError += std::get<0>(Loss);
			DeltaLossLayer = DerivativeOfActivationFunction(ResultForwardPropagation,ResultOutNetwork,TypesActivation) * std::get<1>(Loss);
			BackwardPass(LearningRate);
		}
		TotalLossError = 0.0f;
		AccumulateGradientLoss.SetAllDataWith(0.0f);
		CounterCallGradient = 0;
	}
}

void PH_LSTM_Layer::BackwardPass(float LearningRate)
{
	TuneInputWeight(LearningRate);
	TuneHiddenWeight(LearningRate);
	TuneAllBiases(LearningRate);
}


PHVector PH_LSTM_Layer::CalculateForgetGate()
{
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0)
	{
		ResultForgetGate = ActModule->SigmoidActivationFunction(((CoreAccess->CalculateDotProduct(InputWeight[0],InputDataVector) + CoreAccess->CalculateDotProduct(HiddenWeight[0],ShortTermDataVector)) + Biases[0]));
	}
	return ResultForgetGate;
}

PHVector PH_LSTM_Layer::CalculateInputGate()
{
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0)
	{
		ResultInputGate = ActModule->SigmoidActivationFunction(((CoreAccess->CalculateDotProduct(InputWeight[1],InputDataVector) + CoreAccess->CalculateDotProduct(HiddenWeight[1],ShortTermDataVector)) + Biases[1]));
	}
	return ResultInputGate;
}

PHVector PH_LSTM_Layer::CalculateOutputGate()
{
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0)
	{
		ResultOutputGate = ActModule->SigmoidActivationFunction(((CoreAccess->CalculateDotProduct(InputWeight[2],InputDataVector) + CoreAccess->CalculateDotProduct(HiddenWeight[2],ShortTermDataVector)) + Biases[2]));
	}
	return ResultOutputGate;
}

PHVector PH_LSTM_Layer::CalculateCandidateState()
{
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0)
	{
		ResultCandidateState = ActModule->TanhActivationFunction(((CoreAccess->CalculateDotProduct(InputWeight[3],InputDataVector) + CoreAccess->CalculateDotProduct(HiddenWeight[3],ShortTermDataVector)) + Biases[3]));
	}
	return ResultCandidateState;
}

PHVector PH_LSTM_Layer::CalculateCurrentCellState()
{
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultCellState = (CalculateForgetGate() * LongTermDataVector) + (CalculateInputGate() * CalculateCandidateState());
	}
	return ResultCellState;
}

PHVector PH_LSTM_Layer::CalculateCurrentHiddenState()
{
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultHiddenState = CalculateOutputGate() * ActModule->TanhActivationFunction(CalculateCurrentCellState());
	}
	return ResultHiddenState;
}

PH_LSTM_Layer::~PH_LSTM_Layer() = default;


void PH_LSTM_Layer::TuneHiddenWeight(float LearningRate)
{
	if (GradientType == GradAscent) {
		HiddenWeight[0] = ProximalTrustedRegionUpdate(HiddenWeight[0],CoreAccess->MatrixAddMatrix(HiddenWeight[0], CoreAccess->MatrixMultiplyWithNumber(CalculateDerivativeLossRespectToWeightHiddenForget(), LearningRate)));
		HiddenWeight[1] = ProximalTrustedRegionUpdate(HiddenWeight[1],CoreAccess->MatrixAddMatrix(HiddenWeight[1], CoreAccess->MatrixMultiplyWithNumber(CalculateDerivativeLossRespectToWeightHiddenInput(), LearningRate)));
		HiddenWeight[2] = ProximalTrustedRegionUpdate(HiddenWeight[2],CoreAccess->MatrixAddMatrix(HiddenWeight[2], CoreAccess->MatrixMultiplyWithNumber(CalculateDerivativeLossRespectToWeightHiddenOutput(), LearningRate)));
		HiddenWeight[3] = ProximalTrustedRegionUpdate(HiddenWeight[3],CoreAccess->MatrixAddMatrix(HiddenWeight[3], CoreAccess->MatrixMultiplyWithNumber(CalculateDerivativeLossRespectToWeightHiddenCandidate(), LearningRate)));
	}
	else
	{
		HiddenWeight[0] = ProximalTrustedRegionUpdate(HiddenWeight[0],CoreAccess->MatrixSubtractMatrix(HiddenWeight[0], CoreAccess->MatrixMultiplyWithNumber(CalculateDerivativeLossRespectToWeightHiddenForget(), LearningRate)));
		HiddenWeight[1] = ProximalTrustedRegionUpdate(HiddenWeight[1],CoreAccess->MatrixSubtractMatrix(HiddenWeight[1], CoreAccess->MatrixMultiplyWithNumber(CalculateDerivativeLossRespectToWeightHiddenInput(), LearningRate)));
		HiddenWeight[2] = ProximalTrustedRegionUpdate(HiddenWeight[2],CoreAccess->MatrixSubtractMatrix(HiddenWeight[2], CoreAccess->MatrixMultiplyWithNumber(CalculateDerivativeLossRespectToWeightHiddenOutput(), LearningRate)));
		HiddenWeight[3] = ProximalTrustedRegionUpdate(HiddenWeight[3],CoreAccess->MatrixSubtractMatrix(HiddenWeight[3], CoreAccess->MatrixMultiplyWithNumber(CalculateDerivativeLossRespectToWeightHiddenCandidate(), LearningRate)));
	}
}

void PH_LSTM_Layer::TuneInputWeight(float LearningRate)
{
	if (GradientType == GradAscent) {
		InputWeight[0] = ProximalTrustedRegionUpdate(InputWeight[0],CoreAccess->MatrixAddMatrix(InputWeight[0], CoreAccess->MatrixMultiplyWithNumber(CalculateDerivativeLossRespectToWeightDataForget(), LearningRate)));
		InputWeight[1] = ProximalTrustedRegionUpdate(InputWeight[1],CoreAccess->MatrixAddMatrix(InputWeight[1], CoreAccess->MatrixMultiplyWithNumber(CalculateDerivativeLossRespectToWeightDataInput(), LearningRate)));
		InputWeight[2] = ProximalTrustedRegionUpdate(InputWeight[2],CoreAccess->MatrixAddMatrix(InputWeight[2], CoreAccess->MatrixMultiplyWithNumber(CalculateDerivativeLossRespectToWeightDataOutput(), LearningRate)));
		InputWeight[3] = ProximalTrustedRegionUpdate(InputWeight[3],CoreAccess->MatrixAddMatrix(InputWeight[3], CoreAccess->MatrixMultiplyWithNumber(CalculateDerivativeLossRespectToWeightDataCandidate(), LearningRate)));
	}
	else
	{
		InputWeight[0] = ProximalTrustedRegionUpdate(InputWeight[0],CoreAccess->MatrixSubtractMatrix(InputWeight[0], CoreAccess->MatrixMultiplyWithNumber(CalculateDerivativeLossRespectToWeightDataForget(), LearningRate)));
		InputWeight[1] = ProximalTrustedRegionUpdate(InputWeight[1],CoreAccess->MatrixSubtractMatrix(InputWeight[1], CoreAccess->MatrixMultiplyWithNumber(CalculateDerivativeLossRespectToWeightDataInput(), LearningRate)));
		InputWeight[2] = ProximalTrustedRegionUpdate(InputWeight[2],CoreAccess->MatrixSubtractMatrix(InputWeight[2], CoreAccess->MatrixMultiplyWithNumber(CalculateDerivativeLossRespectToWeightDataOutput(), LearningRate)));
		InputWeight[3] = ProximalTrustedRegionUpdate(InputWeight[3],CoreAccess->MatrixSubtractMatrix(InputWeight[3], CoreAccess->MatrixMultiplyWithNumber(CalculateDerivativeLossRespectToWeightDataCandidate(), LearningRate)));
	}
}

void PH_LSTM_Layer::TuneAllBiases(float LearningRate)
{
	if (GradientType == GradAscent) {
		Biases[0] = ProximalTrustedRegionUpdate(Biases[0],(Biases[0] + (CalculateDerivativeLossRespectToBiasForget()* LearningRate)));
		Biases[1] = ProximalTrustedRegionUpdate(Biases[1],(Biases[1] + (CalculateDerivativeLossRespectToBiasInput() * LearningRate)));
		Biases[2] = ProximalTrustedRegionUpdate(Biases[2],(Biases[2] + (CalculateDerivativeLossRespectToBiasOutput()* LearningRate)));
		Biases[3] = ProximalTrustedRegionUpdate(Biases[3],(Biases[3] + (CalculateDerivativeLossRespectToBiasCandidate()* LearningRate)));
	}
	else
	{
		Biases[0] = ProximalTrustedRegionUpdate(Biases[0],(Biases[0] - (CalculateDerivativeLossRespectToBiasForget()* LearningRate)));
		Biases[1] = ProximalTrustedRegionUpdate(Biases[1],(Biases[1] - (CalculateDerivativeLossRespectToBiasInput()* LearningRate)));
		Biases[2] = ProximalTrustedRegionUpdate(Biases[2],(Biases[2] - (CalculateDerivativeLossRespectToBiasOutput()* LearningRate)));
		Biases[3] = ProximalTrustedRegionUpdate(Biases[3],(Biases[3] - (CalculateDerivativeLossRespectToBiasCandidate()* LearningRate)));
	}
}










/*
 *
 *
 *
 *
 *
 *
 *
 *
 *
 *
 */







void PH_MGU_Layer::Momentum::Init(int InputNodeSize, int OutputNodeSize)
{
	for (int i = 0; i < NUMBER_GATE_MinimalGateUnit; i++) {
		//IxN
		WeightInputMomentum[i].TotalRows = InputNodeSize;
		WeightInputMomentum[i].TotalColumns = OutputNodeSize;
		WeightInputMomentum[i].UpdateInitializeSize();
		WeightInputMomentum[i].SetAllElementWithValue(0.0f);

		//NxN
		WeightHiddenMomentum[i].TotalRows = OutputNodeSize;
		WeightHiddenMomentum[i].TotalColumns = OutputNodeSize;
		WeightHiddenMomentum[i].UpdateInitializeSize();
		WeightHiddenMomentum[i].SetAllElementWithValue(0.0f);

		//N data
		BiasMomentum[i].resize(OutputNodeSize);
		BiasMomentum[i].SetAllDataWith(0.0f);
	}
}

void PH_MGU_Layer::RMSProp::Init(int InputNodeSize, int OutputNodeSize)
{
	for (int i = 0; i < NUMBER_GATE_MinimalGateUnit; i++) {
		//IxN
		WeightInputRMS[i].TotalRows = InputNodeSize;
		WeightInputRMS[i].TotalColumns = OutputNodeSize;
		WeightInputRMS[i].UpdateInitializeSize();
		WeightInputRMS[i].SetAllElementWithValue(0.0f);

		WeightInputRMS_Epsilon.TotalRows = InputNodeSize;
		WeightInputRMS_Epsilon.TotalColumns = OutputNodeSize;
		WeightInputRMS_Epsilon.UpdateInitializeSize();
		WeightInputRMS_Epsilon.SetAllElementWithValue(EPSILON);

		//NxN
		WeightHiddenRMS[i].TotalRows = OutputNodeSize;
		WeightHiddenRMS[i].TotalColumns = OutputNodeSize;
		WeightHiddenRMS[i].UpdateInitializeSize();
		WeightHiddenRMS[i].SetAllElementWithValue(0.0f);

		WeightHiddenRMS_Epsilon.TotalRows = OutputNodeSize;
		WeightHiddenRMS_Epsilon.TotalColumns = OutputNodeSize;
		WeightHiddenRMS_Epsilon.UpdateInitializeSize();
		WeightHiddenRMS_Epsilon.SetAllElementWithValue(EPSILON);

		//N data
		BiasRMS[i].resize(OutputNodeSize);
		BiasRMS[i].SetAllDataWith(0.0f);

		BiasRMS_Epsilon.resize(OutputNodeSize);
		BiasRMS_Epsilon.SetAllDataWith(EPSILON);
	}
}

PH_MGU_Layer::PH_MGU_Layer()
{
	TotalLossError = 0;
}

PH_MGU_Layer::~PH_MGU_Layer() = default;

void PH_MGU_Layer::LoadBackupParameterData()
{
	WeightHidden = ConvertVectorToArray<NUMBER_GATE_MinimalGateUnit>(std::get<0>(ParameterMemory.DownloadParameter(PathNameFile, AgentName, BlockName, NetworkName, LayerID)));
	WeightInput = ConvertVectorToArray<NUMBER_GATE_MinimalGateUnit>(std::get<1>(ParameterMemory.DownloadParameter(PathNameFile, AgentName, BlockName, NetworkName, LayerID)));
	Biases = ConvertVectorToArray<NUMBER_GATE_MinimalGateUnit>(std::get<2>(ParameterMemory.DownloadParameter(PathNameFile, AgentName, BlockName, NetworkName, LayerID)));
}

void PH_MGU_Layer::InitialIdentity(PH_ActivationFunctionTypes ActivationType, PH_GradientType TypeGradient,PH_LossFunctionTypes TypeLoss,const std::string& PathNameFiles, const std::string& NameOfAgent, const std::string& BlockNames,const std::string& NetworkNames, const int LayerIDNum)
{
	this->TypesActivation = ActivationType;
	this->GradientType = TypeGradient;
	this->TypeLossFunction = TypeLoss;
	this->PathNameFile = PathNameFiles;
	this->AgentName = NameOfAgent;
	this->BlockName = BlockNames;
	this->NetworkName = NetworkNames;
	this->LayerID = LayerIDNum;
	ParameterMemory.Init(PH_Architecture::MinimalGate, PathNameFiles, NameOfAgent, BlockNames, NetworkNames, LayerIDNum);
}

void PH_MGU_Layer::Init_DataDistribution(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates)
{
	this->InputNodes = InputFeatureSizeNode;
	this->OutputNodes = OutputSizeNode;
	this->BatchesSizeData = BatchSize;
	this->StepPerUpdate = NumStepsPerUpdates;
	momentum_.Init(InputFeatureSizeNode, OutputSizeNode);
	rms_prop_.Init(InputFeatureSizeNode, OutputSizeNode);

	for (int i = 0; i < NUMBER_GATE_MinimalGateUnit; i++)
	{
		WeightInput[i].TotalRows = InputFeatureSizeNode;
		WeightInput[i].TotalColumns = OutputSizeNode;
		WeightInput[i].UpdateInitializeSize();
		if (TypesActivation == AF_Sigmoid || TypesActivation == AF_Tanh || TypesActivation == AF_Softmax || TypesActivation == AF_GaussianDistribution) {
			WeightInput[i] = CoreAccess->GenXavierDistribution(InputFeatureSizeNode, OutputSizeNode, InputFeatureSizeNode, OutputSizeNode);
		} else
		{
			WeightInput[i] = CoreAccess->GenHeDistribution(InputFeatureSizeNode, OutputSizeNode, InputFeatureSizeNode);
		}

		WeightHidden[i].TotalRows = OutputSizeNode;
		WeightHidden[i].TotalColumns = OutputSizeNode;
		WeightHidden[i].UpdateInitializeSize();
		if (TypesActivation == AF_Sigmoid || TypesActivation == AF_Tanh || TypesActivation == AF_Softmax || TypesActivation == AF_GaussianDistribution) {
			WeightHidden[i] = CoreAccess->GenXavierDistribution(OutputSizeNode, OutputSizeNode, InputFeatureSizeNode, OutputSizeNode);
		} else
		{
			WeightHidden[i] = CoreAccess->GenHeDistribution(OutputSizeNode, OutputSizeNode, InputFeatureSizeNode);
		}


		Biases[i].resize(OutputSizeNode);
		if (TypesActivation == AF_Sigmoid || TypesActivation == AF_Tanh || TypesActivation == AF_Softmax || TypesActivation == AF_GaussianDistribution) {
			Biases[i] = CoreAccess->GenXavierDistribution(OutputSizeNode, InputFeatureSizeNode, OutputSizeNode);
		} else
		{
			Biases[i] = CoreAccess->GenHeDistribution(OutputSizeNode, InputFeatureSizeNode);
		}
	}

	MemoryDataVector.resize(OutputSizeNode);
	MemoryDataVector.SetAllDataWith(0);

	InputDataVector.resize(InputFeatureSizeNode);
	AccumulateGradientLoss.resize(OutputSizeNode);
}

void PH_MGU_Layer::Init_DownloadParameterData(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates)
{
	this->InputNodes = InputFeatureSizeNode;
	this->OutputNodes = OutputSizeNode;
	this->BatchesSizeData = BatchSize;
	this->StepPerUpdate = NumStepsPerUpdates;
	momentum_.Init(InputFeatureSizeNode, OutputSizeNode);
	rms_prop_.Init(InputFeatureSizeNode, OutputSizeNode);

	for (int i = 0; i < NUMBER_GATE_MinimalGateUnit; i++)
	{
		Biases[i].resize(OutputSizeNode);
	}
	WeightHidden = ConvertVectorToArray<NUMBER_GATE_MinimalGateUnit>(std::get<0>(ParameterMemory.DownloadParameter(PathNameFile, AgentName, BlockName, NetworkName, LayerID)));
	WeightInput = ConvertVectorToArray<NUMBER_GATE_MinimalGateUnit>(std::get<1>(ParameterMemory.DownloadParameter(PathNameFile, AgentName, BlockName, NetworkName, LayerID)));
	Biases = ConvertVectorToArray<NUMBER_GATE_MinimalGateUnit>(std::get<2>(ParameterMemory.DownloadParameter(PathNameFile, AgentName, BlockName, NetworkName, LayerID)));

	MemoryDataVector.resize(OutputSizeNode);
	MemoryDataVector.SetAllDataWith(0);

	InputDataVector.resize(InputFeatureSizeNode);
	AccumulateGradientLoss.resize(OutputSizeNode);
}

void PH_MGU_Layer::InputDataLayer(const PHVector& InputData, const PHVector& MemoryData)
{
	if(InputDataVector.size()==InputData.size())
	{
		this->InputDataVector = InputData;
	}

	if (MemoryDataVector.size() == MemoryData.size()) {
		this->MemoryDataVector = MemoryData;
	} else
	{
		this->MemoryDataVector = CoreAccess->ReconstructVector(MemoryData, MemoryDataVector.size());
	}
}

void PH_MGU_Layer::InputDataLayer(const PHVector& InputData)
{
	if(InputDataVector.size()==InputData.size())
	{
		this->InputDataVector = InputData;
	}
}

PHVector PH_MGU_Layer::ForwardPass()
{
	ResultOutNetwork = CalculateHiddenState();
	switch (TypesActivation)
	{
	case AF_Linear:
		ResultForwardPropagation = CalculateHiddenState();
		return CalculateHiddenState();
		break;
	case AF_ReLU:
		ResultForwardPropagation = ActModule->ReLU_ActivationFunction(CalculateHiddenState());
		return ActModule->ReLU_ActivationFunction(CalculateHiddenState());
		break;
	case AF_SiLU:
		ResultForwardPropagation = ActModule->SiLU_ActivationFunction(CalculateHiddenState());
		return ActModule->SiLU_ActivationFunction(CalculateHiddenState());
		break;
	case AF_Sigmoid:
		ResultForwardPropagation = ActModule->SigmoidActivationFunction(CalculateHiddenState());
		return ActModule->SigmoidActivationFunction(CalculateHiddenState());
		break;
	case AF_Tanh:
		ResultForwardPropagation = ActModule->TanhActivationFunction(CalculateHiddenState());
		return ActModule->TanhActivationFunction(CalculateHiddenState());
		break;
	case AF_GaussianDistribution:
		ResultForwardPropagation = ActModule->GaussDistributionActivationFunction(CalculateHiddenState());
		return ActModule->GaussDistributionActivationFunction(CalculateHiddenState());
		break;
	case AF_Softmax:
		ResultForwardPropagation = ActModule->SoftmaxActivationFunction(CalculateHiddenState());
		return ActModule->SoftmaxActivationFunction(CalculateHiddenState());
		break;
	case AF_GumbelSoftmax:
		ResultForwardPropagation = ActModule->GumbelSoftmaxActivationFunction(CalculateHiddenState(),MiddleStageGumbelSoftmax);
		return ActModule->GumbelSoftmaxActivationFunction(CalculateHiddenState(),MiddleStageGumbelSoftmax);
		break;
	}
	return {};
}

void PH_MGU_Layer::GradientLoss(const PHVector& TargetData,const PHVector& TargetHiddenState, float LearningRate, bool bIsOutputLayer)
{
	CounterCallGradient += 1;
	this->AdaptLearningRate = LearningRate;

	//Setup target data based on data size. Reconstruct it if not same
	PHVector TargetDataResult;
	if (TargetData.size() == OutputNodes)
	{
		TargetDataResult = TargetData;
	}
	else
	{
		TargetDataResult = CoreAccess->ReconstructVector(TargetData, OutputNodes);
	}

	//Setup backward hidden state based on data size. Reconstruct if data size not same
	if (TargetHiddenState.size() == MemoryDataVector.size()) {
		this->BackwardHiddenState = TargetHiddenState;
	}
	else
	{
		this->BackwardHiddenState = CoreAccess->ReconstructVector(TargetHiddenState, MemoryDataVector.size());
	}

	//OUTPUT LAYER HAVE DIFFERENT CALCULATION ERROR GRADIENT
	if (bIsOutputLayer)
	{
		const std::tuple<float, float> Loss = CalculateLossFunction(TargetDataResult, ResultForwardPropagation, TypeLossFunction);
		TotalLossError += std::get<0>(Loss);
		AccumulateGradientLoss = AccumulateGradientLoss + DerivativeOfActivationFunction(ResultForwardPropagation,ResultOutNetwork,TypesActivation) * std::get<1>(Loss);
	}

	//CHECK IS CURRENTLY TIME FOR UPDATE PARAMETER OR NOT
	if(CounterCallGradient>=(StepPerUpdate*BatchesSizeData))
	{
		if(bIsOutputLayer)
		{
			DeltaLossLayer = AccumulateGradientLoss / static_cast<float>(StepPerUpdate*BatchesSizeData);
			BackwardPass(LearningRate);
		} else
		{
			const std::tuple<float, float> Loss = CalculateLossFunction(TargetDataResult, ResultForwardPropagation, TypeLossFunction);
			TotalLossError += std::get<0>(Loss);
			DeltaLossLayer = DerivativeOfActivationFunction(ResultForwardPropagation,ResultOutNetwork,TypesActivation) * std::get<1>(Loss);
			BackwardPass(LearningRate);
		}
		TotalLossError = 0.0f;
		AccumulateGradientLoss.SetAllDataWith(0.0f);
		CounterCallGradient = 0;
	}
}

//Update parameter
void PH_MGU_Layer::BackwardPass(float LearningRate)
{
	TuneWeightInput(LearningRate);
	TuneWeightHidden(LearningRate);
	TuneAllBiases(LearningRate);
}

PHVector PH_MGU_Layer::CalculateHiddenState()
{
	if (InputDataVector.size() > 0 && MemoryDataVector.size() > 0) {
		ResultHiddenState = (CoreAccess->NumberSubtractWithVector(CalculateForgetGate(), 1.0f)*MemoryDataVector)+(CalculateForgetGate()*CalculateCandidateState());
	}
	return ResultHiddenState;
}

PHVector PH_MGU_Layer::CalculateForgetGate()
{
	if (InputDataVector.size() > 0 && MemoryDataVector.size() > 0) {
		const PHVector InnerOp = (CoreAccess->CalculateDotProduct(WeightInput[0],InputDataVector)+CoreAccess->CalculateDotProduct(WeightHidden[0],MemoryDataVector))+ Biases[0];
		ResultForgetGate = ActModule->SigmoidActivationFunction(InnerOp);
	}
	return ResultForgetGate;
}

PHVector PH_MGU_Layer::CalculateCandidateState()
{
	if (InputDataVector.size() > 0 && MemoryDataVector.size() > 0) {
		const PHVector InnerOp = ((CoreAccess->CalculateDotProduct(WeightInput[1],InputDataVector)+CoreAccess->CalculateDotProduct(WeightHidden[1],(CalculateForgetGate()*MemoryDataVector)))+ Biases[1]);
		ResultCandidateState = ActModule->TanhActivationFunction(InnerOp);
	}
	return ResultCandidateState;
}

void PH_MGU_Layer::TuneWeightHidden(float LearningRate)
{
	if (GradientType == GradAscent) {
		WeightHidden[0] = ProximalTrustedRegionUpdate(WeightHidden[0],CoreAccess->MatrixAddMatrix(WeightHidden[0], CoreAccess->MatrixMultiplyWithNumber(CalculateDerivativeLossRespectToWeightHiddenForget(), LearningRate)));
		WeightHidden[1] = ProximalTrustedRegionUpdate(WeightHidden[1],CoreAccess->MatrixAddMatrix(WeightHidden[1], CoreAccess->MatrixMultiplyWithNumber(CalculateDerivativeLossRespectToWeightHiddenCandidate(), LearningRate)));
	}
	else
	{
		momentum_.WeightHiddenMomentum[0] = (momentum_.WeightHiddenMomentum[0] * BETA1_LEARNING_RATE) + (CalculateDerivativeLossRespectToWeightHiddenForget() * (1.0f - BETA1_LEARNING_RATE));
		rms_prop_.WeightHiddenRMS[0] = (rms_prop_.WeightHiddenRMS[0] * BETA2_LEARNING_RATE) + ((CalculateDerivativeLossRespectToWeightHiddenForget() ^ 2) * (1.0f - BETA2_LEARNING_RATE));
		const PHMatrix2D DivisorWeight0 = momentum_.WeightHiddenMomentum[0] / (1.0f - BETA1_LEARNING_RATE);
		const PHMatrix2D DividerWeight0 = ((rms_prop_.WeightHiddenRMS[0] / (1.0f - BETA2_LEARNING_RATE)) ^ 0.5f) + rms_prop_.WeightHiddenRMS_Epsilon;
		WeightHidden[0] = ProximalTrustedRegionUpdate(WeightHidden[0],CoreAccess->MatrixSubtractMatrix(WeightHidden[0], CoreAccess->MatrixMultiplyWithNumber((DivisorWeight0/DividerWeight0), LearningRate)));


		momentum_.WeightHiddenMomentum[1] = (momentum_.WeightHiddenMomentum[1] * BETA1_LEARNING_RATE) + (CalculateDerivativeLossRespectToWeightHiddenCandidate() * (1.0f - BETA1_LEARNING_RATE));
		rms_prop_.WeightHiddenRMS[1] = (rms_prop_.WeightHiddenRMS[1] * BETA2_LEARNING_RATE) + ((CalculateDerivativeLossRespectToWeightHiddenCandidate() ^ 2) * (1.0f - BETA2_LEARNING_RATE));
		const PHMatrix2D DivisorWeight1 = momentum_.WeightHiddenMomentum[1] / (1.0f - BETA1_LEARNING_RATE);
		const PHMatrix2D DividerWeight1 = ((rms_prop_.WeightHiddenRMS[1] / (1.0f - BETA2_LEARNING_RATE)) ^ 0.5f) + rms_prop_.WeightHiddenRMS_Epsilon;
		WeightHidden[1] = ProximalTrustedRegionUpdate(WeightHidden[1],CoreAccess->MatrixSubtractMatrix(WeightHidden[1], CoreAccess->MatrixMultiplyWithNumber((DivisorWeight1/DividerWeight1), LearningRate)));
	}
}

void PH_MGU_Layer::TuneWeightInput(float LearningRate)
{
	if (GradientType == GradAscent) {
		WeightInput[0] = ProximalTrustedRegionUpdate(WeightInput[0],CoreAccess->MatrixAddMatrix(WeightInput[0], CoreAccess->MatrixMultiplyWithNumber(CalculateDerivativeLossRespectToWeightDataForget(), LearningRate)));
		WeightInput[1] = ProximalTrustedRegionUpdate(WeightInput[1],CoreAccess->MatrixAddMatrix(WeightInput[1], CoreAccess->MatrixMultiplyWithNumber(CalculateDerivativeLossRespectToWeightDataCandidate(), LearningRate)));
	}
	else
	{
		momentum_.WeightInputMomentum[0] = (momentum_.WeightInputMomentum[0] * BETA1_LEARNING_RATE) + (CalculateDerivativeLossRespectToWeightDataForget() * (1.0f - BETA1_LEARNING_RATE));
		rms_prop_.WeightInputRMS[0] = (rms_prop_.WeightInputRMS[0] * BETA2_LEARNING_RATE) + ((CalculateDerivativeLossRespectToWeightDataForget()^2) * (1.0f - BETA2_LEARNING_RATE));
		const PHMatrix2D DivisorWeight0 = momentum_.WeightInputMomentum[0] / (1.0f - BETA1_LEARNING_RATE);
		const PHMatrix2D DividerWeight0 = ((rms_prop_.WeightInputRMS[0] / (1.0f - BETA2_LEARNING_RATE)) ^ 0.5f) + rms_prop_.WeightInputRMS_Epsilon;
		WeightInput[0] = ProximalTrustedRegionUpdate(WeightInput[0],CoreAccess->MatrixSubtractMatrix(WeightInput[0], CoreAccess->MatrixMultiplyWithNumber((DivisorWeight0/DividerWeight0), LearningRate)));


		momentum_.WeightInputMomentum[1] = (momentum_.WeightInputMomentum[1] * BETA1_LEARNING_RATE) + (CalculateDerivativeLossRespectToWeightDataCandidate() * (1.0f - BETA1_LEARNING_RATE));
		rms_prop_.WeightInputRMS[1] = (rms_prop_.WeightInputRMS[1] * BETA2_LEARNING_RATE) + ((CalculateDerivativeLossRespectToWeightDataCandidate() ^ 2) * (1.0f - BETA2_LEARNING_RATE));
		const PHMatrix2D DivisorWeight1 = momentum_.WeightInputMomentum[1] / (1.0f - BETA1_LEARNING_RATE);
		const PHMatrix2D DividerWeight1 = ((rms_prop_.WeightInputRMS[1] / (1.0f - BETA2_LEARNING_RATE)) ^ 0.5f) + rms_prop_.WeightInputRMS_Epsilon;
		WeightInput[1] = ProximalTrustedRegionUpdate(WeightInput[1],CoreAccess->MatrixSubtractMatrix(WeightInput[1], CoreAccess->MatrixMultiplyWithNumber((DivisorWeight1/DividerWeight1), LearningRate)));
	}
}

void PH_MGU_Layer::TuneAllBiases(float LearningRate)
{
	if (GradientType == GradAscent) {
		Biases[0] = ProximalTrustedRegionUpdate(Biases[0],(Biases[0]+(CalculateDerivativeLossRespectToBiasForget()*LearningRate)));
		Biases[1] = ProximalTrustedRegionUpdate(Biases[1],(Biases[1]+(CalculateDerivativeLossRespectToBiasCandidate()*LearningRate)));
	}
	else
	{
		momentum_.BiasMomentum[0] = (momentum_.BiasMomentum[0] * BETA1_LEARNING_RATE) + (CalculateDerivativeLossRespectToBiasForget() * (1.0f - BETA1_LEARNING_RATE));
		rms_prop_.BiasRMS[0] = (rms_prop_.BiasRMS[0] * BETA2_LEARNING_RATE) + ((CalculateDerivativeLossRespectToBiasForget()^ 2) * (1.0f - BETA2_LEARNING_RATE));
		const PHVector DivisorBias0 = momentum_.BiasMomentum[0] / (1.0f - BETA1_LEARNING_RATE);
		const PHVector DividerBias0 = ((rms_prop_.BiasRMS[0] / (1.0f - BETA2_LEARNING_RATE)) ^ 0.5f) + rms_prop_.BiasRMS_Epsilon;
		Biases[0] = ProximalTrustedRegionUpdate(Biases[0],(Biases[0]-((DivisorBias0/DividerBias0)*LearningRate)));

		momentum_.BiasMomentum[1] = (momentum_.BiasMomentum[1] * BETA1_LEARNING_RATE) + (CalculateDerivativeLossRespectToBiasCandidate() * (1.0f - BETA1_LEARNING_RATE));
		rms_prop_.BiasRMS[1] = (rms_prop_.BiasRMS[1] * BETA2_LEARNING_RATE) + ((CalculateDerivativeLossRespectToBiasCandidate() ^ 2) * (1.0f - BETA2_LEARNING_RATE));
		const PHVector DivisorBias1 = momentum_.BiasMomentum[1] / (1.0f - BETA1_LEARNING_RATE);
		const PHVector DividerBias1 = ((rms_prop_.BiasRMS[1] / (1.0f - BETA2_LEARNING_RATE)) ^ 0.5f) + rms_prop_.BiasRMS_Epsilon;
		Biases[1] = ProximalTrustedRegionUpdate(Biases[1],(Biases[1]-((DivisorBias1/DividerBias1)*LearningRate)));
	}
}






/*
 *
 *
 *
 */





PH_NoiseLayer::PH_NoiseLayer(int InputSize, int OutputSize)
{
	this->InputSizeNode = InputSize;
	this->OutputSizeNode = OutputSize;
	ResultForward.resize(OutputSize);

	Weight.TotalRows = InputSize;
	Weight.TotalColumns = OutputSize;
	Weight.UpdateInitializeSize();

	Bias.resize(OutputSize);
}

PHVector PH_NoiseLayer::Process(const PHVector& PureData, const PHVector& ManipulateData)
{
	if(PureData.GetSize()==InputSizeNode && ManipulateData.GetSize()==OutputSizeNode)
	{
		Weight.InitializeWithGaussDist();
		Bias.InitializeWithGaussDist();

		const PHVector NoiseRes=CoreAccess->CalculateDotProduct(Weight, PureData)+Bias;
		ResultForward = ManipulateData + (NoiseRes*MagnitudeNoise);
		return ResultForward;
	}
	return {};
}

void PH_NoiseLayer::SetMagnitudeNoise(float NewMagnitude)
{
	this->MagnitudeNoise = NewMagnitude;
	this->SmoothMagnitudeSave = NewMagnitude;
}

void PH_NoiseLayer::SetMagnitudeNoiseChange(float TargetMagnitude, int TotalStep)
{
	if (TotalStep > 0) {
		if(SmoothMagnitudeSave>TargetMagnitude)
		{
			if (MagnitudeNoise>TargetMagnitude) {
				const float Delta = (TargetMagnitude - SmoothMagnitudeSave) / (static_cast<float>(TotalStep) + 1e-20f);
				MagnitudeNoise += Delta;
			}
			else
			{
				MagnitudeNoise = TargetMagnitude;
			}
		} else
		{
			if (MagnitudeNoise<TargetMagnitude) {
				const float Delta = (TargetMagnitude - SmoothMagnitudeSave) / (static_cast<float>(TotalStep) + 1e-20f);
				MagnitudeNoise += Delta;
			}
			else
			{
				MagnitudeNoise = TargetMagnitude;
			}
		}
	}
}


#endif
