
#include "pch.h"

#ifndef PH_INF_LAYER_IMPL_CPP
#define PH_INF_LAYER_IMPL_CPP

#include "DLPH_Layer.h"
#include <chrono>


std::string ProcessTypeNeuronToString(PH_ProcessTypeNeuron TypeProcess)
{
	switch(TypeProcess)
	{
	case Init:
		return std::string("Initialization");
		break;
	case ForwardPropagation:
		return std::string("Forward Propagation");
		break;
	case BackwardPropagation:
		return std::string("Backward Propagation");
		break;
	case BackupParameter:
		return std::string("Backup Parameter");
		break;
	case BackupExperienceReplay:
		return std::string("Backup Experience Replay");
		break;
	case NONE_PROCESSNEURON:
		return {};
		break;
	}
	return {};
}



PH_LSTM_Supervised::PH_LSTM_Supervised()
{
	ParameterMemory.Init(PH_Architecture::LongShortTerm,PathNameFile,AgentName,BlockName,NetworkName,LayerID);
}

PH_LSTM_Supervised::~PH_LSTM_Supervised()
{
}

void PH_LSTM_Supervised::AssignTargetSampleData(PHVector TargetData)
{
	if(TargetData.size()>0)
	{
		TargetDataSample = TargetData;
	}
}

void PH_LSTM_Supervised::GradientLoss(const PHVector& TargetData, const PHVector& TargetCellState,float LearningRate,bool bIsOutputLayer)
{
	PH_LSTM_Layer::GradientLoss(TargetData, TargetCellState, LearningRate, bIsOutputLayer);
	this->AdaptLearningRate = LearningRate;
}

PHVector PH_LSTM_Supervised::CalculateLossRespectToInput()
{
	//1xI
	const PHVector Operation1 = CoreAccess->CalculateDotProduct(InputWeight[0],CalculateDerivativeLossRespectToForgetGate());
	//1xI
	const PHVector Operation2 = CoreAccess->CalculateDotProduct(InputWeight[1],CalculateDerivativeLossRespectToInputGate());
	//1xI
	const PHVector Operation3 = CoreAccess->CalculateDotProduct(InputWeight[2],CalculateDerivativeLossRespectToOutputGate());
	//1xI
	const PHVector Operation4 = CoreAccess->CalculateDotProduct(InputWeight[3],CalculateDerivativeLossRespectToCandidateState());
	return (Operation1+Operation2+Operation3+Operation4);
}

PHVector PH_LSTM_Supervised::CalculateLossRespectToPrevHiddenState()
{
	//1xN
	const PHVector Operation1 = CoreAccess->CalculateDotProduct(HiddenWeight[0],CalculateDerivativeLossRespectToForgetGate());
	//1xN
	const PHVector Operation2 = CoreAccess->CalculateDotProduct(HiddenWeight[1],CalculateDerivativeLossRespectToInputGate());
	//1xN
	const PHVector Operation3 = CoreAccess->CalculateDotProduct(HiddenWeight[2],CalculateDerivativeLossRespectToOutputGate());
	//1xN
	const PHVector Operation4 = CoreAccess->CalculateDotProduct(HiddenWeight[3],CalculateDerivativeLossRespectToCandidateState());
	return (Operation1+Operation2+Operation3+Operation4);
}

PHVector PH_LSTM_Supervised::CalculateLossRespectToPrevCellState()
{
	return (CalculateDerivativeLossRespectToCurrentCellState()*ResultForgetGate);
}

PHVector PH_LSTM_Supervised::CalculateDerivativeLossRespectToCurrentCellState()
{
	PHVector ResultLToCState;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		const PHVector ResultHToC = (ResultOutputGate*CoreAccess->NumberSubtractWithVector((ActModule->TanhActivationFunction(ResultCellState)^2), 1.0f));
		ResultLToCState = (DeltaLossLayer*ResultHToC)+BackwardCellState;
	}
	return ResultLToCState;
}

PHVector PH_LSTM_Supervised::CalculateDerivativeLossRespectToCandidateState()
{
	PHVector ResultLToCaState;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToCaState = (CalculateDerivativeLossRespectToCurrentCellState()*(ResultInputGate*CoreAccess->NumberSubtractWithVector((ResultCandidateState^2),1.0)));
	}
	return ResultLToCaState;
}

PHVector PH_LSTM_Supervised::CalculateDerivativeLossRespectToOutputGate()
{
	PHVector ResultLToOGate;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToOGate = ((DeltaLossLayer*ActModule->TanhActivationFunction(ResultCellState))*ResultOutputGate*CoreAccess->NumberSubtractWithVector(ResultOutputGate,1.0));
	}
	return ResultLToOGate;
}

PHVector PH_LSTM_Supervised::CalculateDerivativeLossRespectToInputGate()
{
	PHVector ResultLToIGate;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToIGate =((CalculateDerivativeLossRespectToCurrentCellState()*ResultCandidateState)*ResultInputGate*CoreAccess->NumberSubtractWithVector(ResultInputGate,1.0));
	}
	return ResultLToIGate;
}

PHVector PH_LSTM_Supervised::CalculateDerivativeLossRespectToForgetGate()
{
	PHVector ResultLToFGate;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToFGate = ((CalculateDerivativeLossRespectToCurrentCellState()*LongTermDataVector)*ResultForgetGate*CoreAccess->NumberSubtractWithVector(ResultForgetGate,1.0));
	}
	return ResultLToFGate;
}

PHMatrix2D PH_LSTM_Supervised::CalculateDerivativeLossRespectToWeightHiddenInput()
{
	PHMatrix2D ResultLToWHI;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToWHI = CoreAccess->CalculateDotVectorOuter(CalculateDerivativeLossRespectToInputGate(), ShortTermDataVector);
	}
	return ResultLToWHI;
}

PHMatrix2D PH_LSTM_Supervised::CalculateDerivativeLossRespectToWeightHiddenForget()
{
	PHMatrix2D ResultLToWHF;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToWHF = CoreAccess->CalculateDotVectorOuter(CalculateDerivativeLossRespectToForgetGate(), ShortTermDataVector);
	}
	return ResultLToWHF;
}

PHMatrix2D PH_LSTM_Supervised::CalculateDerivativeLossRespectToWeightHiddenOutput()
{
	PHMatrix2D ResultLToWHO;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToWHO = CoreAccess->CalculateDotVectorOuter(CalculateDerivativeLossRespectToOutputGate(),ShortTermDataVector);
	}
	return ResultLToWHO;
}

PHMatrix2D PH_LSTM_Supervised::CalculateDerivativeLossRespectToWeightHiddenCandidate()
{
	PHMatrix2D ResultLToWCS;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToWCS = CoreAccess->CalculateDotVectorOuter(CalculateDerivativeLossRespectToCandidateState(),ShortTermDataVector);
	}
	return ResultLToWCS;
}

PHMatrix2D PH_LSTM_Supervised::CalculateDerivativeLossRespectToWeightDataInput()
{
	PHMatrix2D ResultLToWDI;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToWDI = CoreAccess->CalculateDotVectorOuter(InputDataVector, CalculateDerivativeLossRespectToInputGate());
	}
	return ResultLToWDI;
}

PHMatrix2D PH_LSTM_Supervised::CalculateDerivativeLossRespectToWeightDataForget()
{
	PHMatrix2D ResultLToWDF;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToWDF = CoreAccess->CalculateDotVectorOuter(InputDataVector, CalculateDerivativeLossRespectToForgetGate());
	}
	return ResultLToWDF;
}

PHMatrix2D PH_LSTM_Supervised::CalculateDerivativeLossRespectToWeightDataOutput()
{
	PHMatrix2D ResultLToWDO;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToWDO = CoreAccess->CalculateDotVectorOuter(InputDataVector, CalculateDerivativeLossRespectToOutputGate());
	}
	return ResultLToWDO;
}

PHMatrix2D PH_LSTM_Supervised::CalculateDerivativeLossRespectToWeightDataCandidate()
{
	PHMatrix2D ResultLToWDC;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToWDC = CoreAccess->CalculateDotVectorOuter(InputDataVector, CalculateDerivativeLossRespectToCandidateState());
	}
	return ResultLToWDC;
}

PHVector PH_LSTM_Supervised::CalculateDerivativeLossRespectToBiasInput()
{
	PHVector ResultLToBI;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToBI = CalculateDerivativeLossRespectToInputGate();
	}
	return ResultLToBI;
}

PHVector PH_LSTM_Supervised::CalculateDerivativeLossRespectToBiasForget()
{
	PHVector ResultLToBF;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToBF = CalculateDerivativeLossRespectToForgetGate();
	}
	return ResultLToBF;
}

PHVector PH_LSTM_Supervised::CalculateDerivativeLossRespectToBiasOutput()
{
	PHVector ResultLToBO;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToBO = CalculateDerivativeLossRespectToOutputGate();
	}
	return ResultLToBO;
}

PHVector PH_LSTM_Supervised::CalculateDerivativeLossRespectToBiasCandidate()
{
	PHVector ResultLToBC;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToBC = CalculateDerivativeLossRespectToCandidateState();
	}
	return ResultLToBC;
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
 *
 */
ValueBasedRL::PH_Q_LSTM::PH_Q_LSTM()
{
	AdaptLearningRate = 0.1f;
	LayerID = 0;
	InputNodes = 1;
	OutputNodes = 1;
	StepPerUpdate = 1;
	ParameterMemory.Init(PH_Architecture::LongShortTerm, PathNameFile, AgentName, BlockName, NetworkName, LayerID);
}

void ValueBasedRL::PH_Q_LSTM::SetPathParameterBackupFiles(const std::string& PathBackup)
{
	ParameterMemory.Init(PH_Architecture::LongShortTerm, PathBackup, AgentName, BlockName, NetworkName, LayerID);
}

void ValueBasedRL::PH_Q_LSTM::InitialIdentity(PH_ActivationFunctionTypes TypeActivation, PH_GradientType TypeGradient,PH_LossFunctionTypes TypeLoss, const std::string& PathNameFiles, const std::string& NameAgent,
	const std::string& BlockNames, const std::string& NetworkNames, const int LayerIDNum)
{
	PH_LSTM_Layer::InitialIdentity(TypeActivation, TypeGradient, TypeLoss, PathNameFiles, NameAgent, BlockNames,NetworkNames, LayerIDNum);
}

void ValueBasedRL::PH_Q_LSTM::Init_DataDistribution(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize,int NumStepsPerUpdates)
{
	PH_LSTM_Layer::Init_DataDistribution(InputFeatureSizeNode, OutputSizeNode,BatchSize,NumStepsPerUpdates);
}

void ValueBasedRL::PH_Q_LSTM::Init_DownloadParameterData(int InputFeatureSizeNode,int OutputSizeNode,int BatchSize,int NumStepsPerUpdates)
{
	PH_LSTM_Layer::Init_DownloadParameterData(InputFeatureSizeNode, OutputSizeNode,BatchSize,NumStepsPerUpdates);
}

void ValueBasedRL::PH_Q_LSTM::InputDataLayer(const PHVector& InputData)
{
	PH_LSTM_Layer::InputDataLayer(InputData);
}

PHVector ValueBasedRL::PH_Q_LSTM::ForwardPass()
{
	return PH_LSTM_Layer::ForwardPass();
}

void ValueBasedRL::PH_Q_LSTM::GradientLoss(const PHVector& TargetData, const PHVector& TargetCellState,float LearningRate,bool bIsOutputLayer)
{
	PH_LSTM_Layer::GradientLoss(TargetData, TargetCellState, LearningRate, bIsOutputLayer);
	this->AdaptLearningRate = LearningRate;
}

void ValueBasedRL::PH_Q_LSTM::ReceiveTunableParameter(const PH_Q_LSTM& SourceValueModule)
{
	this->HiddenWeight = SourceValueModule.HiddenWeight;
	this->InputWeight = SourceValueModule.InputWeight;
	this->Biases = SourceValueModule.Biases;
	this->LongTermDataVector = SourceValueModule.LongTermDataVector;
	this->ShortTermDataVector = SourceValueModule.ShortTermDataVector;

	ResultForgetGate = SourceValueModule.ResultForgetGate;
	ResultInputGate = SourceValueModule.ResultInputGate;
	ResultOutputGate = SourceValueModule.ResultOutputGate;
	ResultCandidateState = SourceValueModule.ResultCandidateState;
	ResultCellState = SourceValueModule.ResultCellState;
	ResultForwardPropagation = SourceValueModule.ResultForwardPropagation;
}

void ValueBasedRL::PH_Q_LSTM::TransferTunableParameter(PH_Q_LSTM& DestValueModule)
{
	DestValueModule.HiddenWeight = this->HiddenWeight;
	DestValueModule.InputWeight = this->InputWeight;
	DestValueModule.Biases = this->Biases;
	DestValueModule.LongTermDataVector = this->LongTermDataVector;
	DestValueModule.ShortTermDataVector = this->ShortTermDataVector;

	DestValueModule.ResultForgetGate = this->ResultForgetGate;
	DestValueModule.ResultInputGate = this->ResultInputGate;
	DestValueModule.ResultOutputGate = this->ResultOutputGate;
	DestValueModule.ResultCandidateState = this->ResultCandidateState;
	DestValueModule.ResultCellState = this->ResultCellState;
	DestValueModule.ResultForwardPropagation = this->ResultForwardPropagation;
}

void ValueBasedRL::PH_Q_LSTM::SoftCopyReceive(const PH_Q_LSTM& Source, float Alpha)
{
	for (int i = 0; i < NUMBER_GATE_LSTM; i++) {
		this->HiddenWeight[i] = CoreAccess->MatrixAddMatrix(CoreAccess->MatrixMultiplyWithNumber(Source.HiddenWeight[i], Alpha), CoreAccess->MatrixMultiplyWithNumber(this->HiddenWeight[i], (1.0f - Alpha)));
		this->InputWeight[i] = CoreAccess->MatrixAddMatrix(CoreAccess->MatrixMultiplyWithNumber(Source.InputWeight[i], Alpha), CoreAccess->MatrixMultiplyWithNumber(this->InputWeight[i], (1.0f - Alpha)));
		this->Biases[i] = ((Source.Biases[i]*Alpha)+(this->Biases[i]*(1.0f - Alpha)));
	}
	this->LongTermDataVector = ((Source.LongTermDataVector*Alpha) + (this->LongTermDataVector*(1.0f - Alpha)));
	this->ShortTermDataVector = ((Source.ShortTermDataVector*Alpha) + (this->ShortTermDataVector*(1.0f - Alpha)));
}

void ValueBasedRL::PH_Q_LSTM::StoreAndWriteParameterMemory()
{
	ParameterMemory.StoreParameter(ConvertArrayToVector(HiddenWeight), ConvertArrayToVector(InputWeight), ConvertArrayToVector(Biases));
}

void ValueBasedRL::PH_Q_LSTM::ClippingWeightData(float LowestClip, float HighestClip)
{
	//CLIPPING INPUT WEIGHT
	for (int i = 0; i < NUMBER_GATE_LSTM; i++) {
		for (int r = 0; r < InputNodes; r++)
		{
			for (int c = 0; c < OutputNodes; c++)
			{
				if (InputWeight[i].GetElementOnIndex(r, c) < LowestClip)
				{
					InputWeight[i].SetElementOnIndex(r, c, LowestClip);
				} elif(InputWeight[i].GetElementOnIndex(r, c) > HighestClip)
				{
					InputWeight[i].SetElementOnIndex(r, c, HighestClip);
				}
			}
		}
	}

	//CLIPPING HIDDEN WEIGHT
	for (int i = 0; i < NUMBER_GATE_LSTM; i++) {
		for (int r = 0; r < OutputNodes; r++)
		{
			for (int c = 0; c < OutputNodes; c++)
			{
				if (HiddenWeight[i].GetElementOnIndex(r, c) < LowestClip)
				{
					HiddenWeight[i].SetElementOnIndex(r, c, LowestClip);
				} elif(HiddenWeight[i].GetElementOnIndex(r, c) > HighestClip)
				{
					HiddenWeight[i].SetElementOnIndex(r, c, HighestClip);
				}
			}
		}
	}
}

void ValueBasedRL::PH_Q_LSTM::ClippingBiasData(float LowestClip, float HighestClip)
{
	//CLIPPING BIAS
	for (int i = 0; i < NUMBER_GATE_LSTM; i++) {
		for (int d = 0; d < OutputNodes; d++)
		{
			if (Biases[i][d] < LowestClip)
			{
				Biases[i][d] = LowestClip;
			} elif(Biases[i][d] > HighestClip)
			{
				Biases[i][d] = HighestClip;
			}
		}
	}
}

PHVector ValueBasedRL::PH_Q_LSTM::CalculateLossRespectToInput()
{
	//1xI
	const PHVector Operation1 = CoreAccess->CalculateDotProduct(InputWeight[0], CalculateDerivativeLossRespectToForgetGate());
	//1xI
	const PHVector Operation2 = CoreAccess->CalculateDotProduct(InputWeight[1],CalculateDerivativeLossRespectToInputGate());
	//1xI
	const PHVector Operation3 = CoreAccess->CalculateDotProduct(InputWeight[2],CalculateDerivativeLossRespectToOutputGate());
	//1xI
	const PHVector Operation4 = CoreAccess->CalculateDotProduct(InputWeight[3],CalculateDerivativeLossRespectToCandidateState());
	return (Operation1+Operation2+Operation3+Operation4);
}

PHVector ValueBasedRL::PH_Q_LSTM::CalculateLossRespectToPrevHiddenState()
{
	//1xN
	const PHVector Operation1 = CoreAccess->CalculateDotProduct(HiddenWeight[0],CalculateDerivativeLossRespectToForgetGate());
	//1xN
	const PHVector Operation2 = CoreAccess->CalculateDotProduct(HiddenWeight[1],CalculateDerivativeLossRespectToInputGate());
	//1xN
	const PHVector Operation3 = CoreAccess->CalculateDotProduct(HiddenWeight[2],CalculateDerivativeLossRespectToOutputGate());
	//1xN
	const PHVector Operation4 = CoreAccess->CalculateDotProduct(HiddenWeight[3],CalculateDerivativeLossRespectToCandidateState());
	return (Operation1+Operation2+Operation3+Operation4);
}

PHVector ValueBasedRL::PH_Q_LSTM::CalculateLossRespectToPrevCellState()
{
	return (CalculateDerivativeLossRespectToCurrentCellState()*ResultForgetGate);
}


PHVector ValueBasedRL::PH_Q_LSTM::CalculateDerivativeLossRespectToCurrentCellState()
{
	PHVector ResultLToCState;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		const PHVector ResultHToC = (ResultOutputGate*CoreAccess->NumberSubtractWithVector((ActModule->TanhActivationFunction(ResultCellState)^2), 1.0f));
		ResultLToCState = ((DeltaLossLayer*ResultHToC)+BackwardCellState);
	}
	return ResultLToCState;
}

PHVector ValueBasedRL::PH_Q_LSTM::CalculateDerivativeLossRespectToCandidateState()
{
	PHVector ResultLToCaState;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToCaState = (CalculateDerivativeLossRespectToCurrentCellState()*(ResultInputGate*CoreAccess->NumberSubtractWithVector(ResultCandidateState^2, 1.0)));
	}
	return ResultLToCaState;
}

PHVector ValueBasedRL::PH_Q_LSTM::CalculateDerivativeLossRespectToOutputGate()
{
	PHVector ResultLToOGate;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToOGate = ((DeltaLossLayer*ActModule->TanhActivationFunction(ResultCellState))*ResultOutputGate * CoreAccess->NumberSubtractWithVector(ResultOutputGate, 1.0));
	}
	return ResultLToOGate;
}

PHVector ValueBasedRL::PH_Q_LSTM::CalculateDerivativeLossRespectToInputGate()
{
	PHVector ResultLToIGate;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToIGate =((CalculateDerivativeLossRespectToCurrentCellState()*ResultCandidateState)*ResultInputGate * CoreAccess->NumberSubtractWithVector(ResultInputGate, 1.0));
	}
	return ResultLToIGate;
}

PHVector ValueBasedRL::PH_Q_LSTM::CalculateDerivativeLossRespectToForgetGate()
{
	PHVector ResultLToFGate;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToFGate = ((CalculateDerivativeLossRespectToCurrentCellState()*LongTermDataVector)*ResultForgetGate * CoreAccess->NumberSubtractWithVector(ResultForgetGate, 1.0));
	}
	return ResultLToFGate;
}



PHMatrix2D ValueBasedRL::PH_Q_LSTM::CalculateDerivativeLossRespectToWeightHiddenInput()
{
	PHMatrix2D ResultLToWHI;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToWHI = CoreAccess->CalculateDotVectorOuter(CalculateDerivativeLossRespectToInputGate(), ShortTermDataVector);
	}
	return ResultLToWHI;
}

PHMatrix2D ValueBasedRL::PH_Q_LSTM::CalculateDerivativeLossRespectToWeightHiddenForget()
{
	PHMatrix2D ResultLToWHF;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToWHF = CoreAccess->CalculateDotVectorOuter(CalculateDerivativeLossRespectToForgetGate(), ShortTermDataVector);
	}
	return ResultLToWHF;
}

PHMatrix2D ValueBasedRL::PH_Q_LSTM::CalculateDerivativeLossRespectToWeightHiddenOutput()
{
	PHMatrix2D ResultLToWHO;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToWHO = CoreAccess->CalculateDotVectorOuter(CalculateDerivativeLossRespectToOutputGate(), ShortTermDataVector);
	}
	return ResultLToWHO;
}

PHMatrix2D ValueBasedRL::PH_Q_LSTM::CalculateDerivativeLossRespectToWeightHiddenCandidate()
{
	PHMatrix2D ResultLToWHC;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToWHC = CoreAccess->CalculateDotVectorOuter(CalculateDerivativeLossRespectToCandidateState(), ShortTermDataVector);
	}
	return ResultLToWHC;
}

PHMatrix2D ValueBasedRL::PH_Q_LSTM::CalculateDerivativeLossRespectToWeightDataInput()
{
	PHMatrix2D ResultLToWDI;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToWDI = CoreAccess->CalculateDotVectorOuter(InputDataVector, CalculateDerivativeLossRespectToInputGate());
	}
	return ResultLToWDI;
}

PHMatrix2D ValueBasedRL::PH_Q_LSTM::CalculateDerivativeLossRespectToWeightDataForget()
{
	PHMatrix2D ResultLToWDF;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToWDF = CoreAccess->CalculateDotVectorOuter(InputDataVector, CalculateDerivativeLossRespectToForgetGate());
	}
	return ResultLToWDF;
}

PHMatrix2D ValueBasedRL::PH_Q_LSTM::CalculateDerivativeLossRespectToWeightDataOutput()
{
	PHMatrix2D ResultLToWDO;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToWDO = CoreAccess->CalculateDotVectorOuter(InputDataVector, CalculateDerivativeLossRespectToOutputGate());
	}
	return ResultLToWDO;
}

PHMatrix2D ValueBasedRL::PH_Q_LSTM::CalculateDerivativeLossRespectToWeightDataCandidate()
{
	PHMatrix2D ResultLToWDC;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToWDC = CoreAccess->CalculateDotVectorOuter(InputDataVector, CalculateDerivativeLossRespectToCandidateState());
	}
	return ResultLToWDC;
}

PHVector ValueBasedRL::PH_Q_LSTM::CalculateDerivativeLossRespectToBiasInput()
{
	PHVector ResultLToBI;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToBI = CalculateDerivativeLossRespectToInputGate();
	}
	return ResultLToBI;
}

PHVector ValueBasedRL::PH_Q_LSTM::CalculateDerivativeLossRespectToBiasForget()
{
	PHVector ResultLToBF;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToBF = CalculateDerivativeLossRespectToForgetGate();
	}
	return ResultLToBF;
}

PHVector ValueBasedRL::PH_Q_LSTM::CalculateDerivativeLossRespectToBiasOutput()
{
	PHVector ResultLToBO;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToBO = CalculateDerivativeLossRespectToOutputGate();
	}
	return ResultLToBO;
}

PHVector ValueBasedRL::PH_Q_LSTM::CalculateDerivativeLossRespectToBiasCandidate()
{
	PHVector ResultLToBC;
	if (InputDataVector.size() > 0 && ShortTermDataVector.size() > 0 && LongTermDataVector.size() > 0)
	{
		ResultLToBC = CalculateDerivativeLossRespectToCandidateState();
	}
	return ResultLToBC;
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


ValueBasedRL::PH_Q_MGU::PH_Q_MGU()
{
	AdaptLearningRate = 0.1f;
	LayerID = 0;
	InputNodes = 2;
	StepPerUpdate = 1;
	OutputNodes = 2;
	ParameterMemory.Init(PH_Architecture::MinimalGate, PathNameFile, AgentName, BlockName, NetworkName, LayerID);
}


void ValueBasedRL::PH_Q_MGU::SetPathParameterBackupFiles(const std::string& PathBackup)
{
	ParameterMemory.Init(PH_Architecture::MinimalGate, PathBackup, AgentName, BlockName, NetworkName, LayerID);
}

void ValueBasedRL::PH_Q_MGU::InitialIdentity(PH_ActivationFunctionTypes ActivationType, PH_GradientType TypeGradient,
	PH_LossFunctionTypes TypeLoss, const std::string& PathNameFiles, const std::string& NameOfAgent,
	const std::string& BlockNames, const std::string& NetworkNames, const int LayerIDNum)
{
	PH_MGU_Layer::InitialIdentity(ActivationType, TypeGradient, TypeLoss, PathNameFiles, NameOfAgent, BlockNames,NetworkNames, LayerIDNum);
}

void ValueBasedRL::PH_Q_MGU::Init_DataDistribution(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates)
{
	PH_MGU_Layer::Init_DataDistribution(InputFeatureSizeNode, OutputSizeNode,BatchSize,NumStepsPerUpdates);
}

void ValueBasedRL::PH_Q_MGU::Init_DownloadParameterData(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates)
{
	PH_MGU_Layer::Init_DownloadParameterData(InputFeatureSizeNode, OutputSizeNode,BatchSize,NumStepsPerUpdates);
}

void ValueBasedRL::PH_Q_MGU::InputDataLayer(const PHVector& InputData, const PHVector& MemoryData)
{
	PH_MGU_Layer::InputDataLayer(InputData, MemoryData);
}

void ValueBasedRL::PH_Q_MGU::InputDataLayer(const PHVector& InputData)
{
	PH_MGU_Layer::InputDataLayer(InputData);
}

PHVector ValueBasedRL::PH_Q_MGU::ForwardPass()
{
	return PH_MGU_Layer::ForwardPass();
}

void ValueBasedRL::PH_Q_MGU::GradientLoss(const PHVector& TargetData, const PHVector& TargetHiddenState,float LearningRate,bool bIsOutputLayer)
{
	PH_MGU_Layer::GradientLoss(TargetData, TargetHiddenState, LearningRate, bIsOutputLayer);
	this->AdaptLearningRate = LearningRate;
}


void ValueBasedRL::PH_Q_MGU::StoreAndWriteParameterMemory()
{
	ParameterMemory.StoreParameter(ConvertArrayToVector(WeightHidden), ConvertArrayToVector(WeightInput), ConvertArrayToVector(Biases));
}


void ValueBasedRL::PH_Q_MGU::ReceiveTunableParameter(const PH_Q_MGU& ValueModule)
{
	this->WeightHidden = ValueModule.WeightHidden;
	this->WeightInput = ValueModule.WeightInput;
	this->Biases = ValueModule.Biases;
	this->MemoryDataVector = ValueModule.MemoryDataVector;

	ResultForgetGate = ValueModule.ResultForgetGate;
	ResultCandidateState = ValueModule.ResultCandidateState;
	ResultHiddenState = ValueModule.ResultHiddenState;
	ResultForwardPropagation = ValueModule.ResultForwardPropagation;
}

void ValueBasedRL::PH_Q_MGU::TransferTunableParameter(PH_Q_MGU& DestValueModule)
{
	DestValueModule.WeightHidden = this->WeightHidden;
	DestValueModule.WeightInput = this->WeightInput;
	DestValueModule.Biases = this->Biases;
	DestValueModule.MemoryDataVector = this->MemoryDataVector;

	DestValueModule.ResultForgetGate = ResultForgetGate;
	DestValueModule.ResultCandidateState = ResultCandidateState;
	DestValueModule.ResultHiddenState = ResultHiddenState;
	DestValueModule.ResultForwardPropagation = ResultForwardPropagation;
}

void ValueBasedRL::PH_Q_MGU::SoftCopyReceive(const PH_Q_MGU& Source, float Alpha)
{
	for (int i = 0; i < NUMBER_GATE_MinimalGateUnit; i++) {
		this->WeightHidden[i] = CoreAccess->MatrixAddMatrix(CoreAccess->MatrixMultiplyWithNumber(Source.WeightHidden[i], Alpha), CoreAccess->MatrixMultiplyWithNumber(this->WeightHidden[i], (1.0f - Alpha)));
		this->WeightInput[i] = CoreAccess->MatrixAddMatrix(CoreAccess->MatrixMultiplyWithNumber(Source.WeightInput[i], Alpha), CoreAccess->MatrixMultiplyWithNumber(this->WeightInput[i], (1.0f - Alpha)));
		this->Biases[i] = ((Source.Biases[i]*Alpha)+(this->Biases[i]*(1.0f - Alpha)));
	}
	this->MemoryDataVector = ((Source.MemoryDataVector*Alpha)+(this->MemoryDataVector*(1.0f - Alpha)));
}

void ValueBasedRL::PH_Q_MGU::ClippingWeightData(float LowestClip, float HighestClip)
{
	//CLIPPING INPUT WEIGHT
	for (int i = 0; i < NUMBER_GATE_MinimalGateUnit; i++) {
		for (int r = 0; r < InputNodes; r++)
		{
			for (int c = 0; c < OutputNodes; c++)
			{
				if (WeightInput[i].GetElementOnIndex(r, c) < LowestClip)
				{
					WeightInput[i].SetElementOnIndex(r, c, LowestClip);
				} elif(WeightInput[i].GetElementOnIndex(r, c) > HighestClip)
				{
					WeightInput[i].SetElementOnIndex(r, c, HighestClip);
				}
			}
		}
	}

	//CLIPPING HIDDEN WEIGHT
	for (int i = 0; i < NUMBER_GATE_MinimalGateUnit; i++) {
		for (int r = 0; r < OutputNodes; r++)
		{
			for (int c = 0; c < OutputNodes; c++)
			{
				if (WeightHidden[i].GetElementOnIndex(r, c) < LowestClip)
				{
					WeightHidden[i].SetElementOnIndex(r, c, LowestClip);
				} elif(WeightHidden[i].GetElementOnIndex(r, c) > HighestClip)
				{
					WeightHidden[i].SetElementOnIndex(r, c, HighestClip);
				}
			}
		}
	}
}

void ValueBasedRL::PH_Q_MGU::ClippingBiasData(float LowestClip, float HighestClip)
{
	//CLIPPING BIAS
	for (int i = 0; i < NUMBER_GATE_MinimalGateUnit; i++) {
		for (int d = 0; d < OutputNodes; d++)
		{
			if (Biases[i][d] < LowestClip)
			{
				Biases[i][d] = LowestClip;
			} elif(Biases[i][d] > HighestClip)
			{
				Biases[i][d] = HighestClip;
			}
		}
	}
}

PHVector ValueBasedRL::PH_Q_MGU::CalculateHiddenState()
{
	return PH_MGU_Layer::CalculateHiddenState();
}

PHVector ValueBasedRL::PH_Q_MGU::CalculateLossRespectToInput()
{
	//1xI
	const PHVector Operation1 = CoreAccess->CalculateDotProduct(WeightInput[0],CalculateDerivativeLossRespectToForgetGate());
	//1xI
	const PHVector Operation2 = CoreAccess->CalculateDotProduct(WeightInput[1],CalculateDerivativeLossRespectToCandidateState());
	return (Operation1+Operation2);
}

PHVector ValueBasedRL::PH_Q_MGU::CalculateLossRespectToPrevHiddenState()
{
	//1xN
	const PHVector Operation1 = CoreAccess->CalculateDotProduct(WeightHidden[0],CalculateDerivativeLossRespectToForgetGate());
	//1xN
	const PHVector Operation2 = CoreAccess->CalculateDotProduct(WeightHidden[1],(CalculateDerivativeLossRespectToCandidateState()*ResultForgetGate));
	//1xN
	const PHVector Operation3 = (DeltaLossLayer*CoreAccess->NumberSubtractWithVector(ResultForgetGate, 1.0));
	return (Operation1+Operation2+Operation3);
}

PHVector ValueBasedRL::PH_Q_MGU::CalculateLossRespectToCurrentHiddenState()
{
	return DeltaLossLayer + (BackwardHiddenState*CoreAccess->NumberSubtractWithVector(ResultForgetGate, 1.0));
}

PHVector ValueBasedRL::PH_Q_MGU::CalculateDerivativeLossRespectToCandidateState()
{
	PHVector ResultLToCState;
	if (InputDataVector.size() > 0 && MemoryDataVector.size() > 0)
	{
		ResultLToCState = (CalculateLossRespectToCurrentHiddenState()*ResultForgetGate)*CoreAccess->NumberSubtractWithVector(ResultCandidateState^2,1.0);
	}
	return ResultLToCState;
}

PHVector ValueBasedRL::PH_Q_MGU::CalculateDerivativeLossRespectToForgetGate()
{
	PHVector ResultLToForgetGate;
	if (InputDataVector.size() > 0 && MemoryDataVector.size() > 0)
	{
		//1 rows x N columns
		const PHVector Operation1 = (CalculateDerivativeLossRespectToCandidateState()*CoreAccess->CalculateDotProduct(WeightHidden[1],MemoryDataVector));
		const PHVector Operation2 = (CalculateLossRespectToCurrentHiddenState()*(ResultCandidateState - MemoryDataVector));
		ResultLToForgetGate = ((Operation1+Operation2)*ResultForgetGate * CoreAccess->NumberSubtractWithVector(ResultForgetGate, 1.0));
	}
	return ResultLToForgetGate;
}

PHMatrix2D ValueBasedRL::PH_Q_MGU::CalculateDerivativeLossRespectToWeightDataForget()
{
	PHMatrix2D ResultLToWDF;
	if (InputDataVector.size() > 0 && MemoryDataVector.size() > 0)
	{
		ResultLToWDF = CoreAccess->CalculateDotVectorOuter(InputDataVector, CalculateDerivativeLossRespectToForgetGate());
	}
	return ResultLToWDF;
}

PHMatrix2D ValueBasedRL::PH_Q_MGU::CalculateDerivativeLossRespectToWeightDataCandidate()
{
	PHMatrix2D ResultLToWDC;
	if (InputDataVector.size() > 0 && MemoryDataVector.size() > 0)
	{
		ResultLToWDC = CoreAccess->CalculateDotVectorOuter(InputDataVector, CalculateDerivativeLossRespectToCandidateState());
	}
	return ResultLToWDC;
}


PHMatrix2D ValueBasedRL::PH_Q_MGU::CalculateDerivativeLossRespectToWeightHiddenForget()
{
	PHMatrix2D ResultLToWHF;
	if (InputDataVector.size() > 0 && MemoryDataVector.size() > 0)
	{
		ResultLToWHF = CoreAccess->CalculateDotVectorOuter(MemoryDataVector, CalculateDerivativeLossRespectToForgetGate());
	}
	return ResultLToWHF;
}

PHMatrix2D ValueBasedRL::PH_Q_MGU::CalculateDerivativeLossRespectToWeightHiddenCandidate()
{
	PHMatrix2D ResultLToWHC;
	if (InputDataVector.size() > 0 && MemoryDataVector.size() > 0)
	{
		ResultLToWHC = CoreAccess->CalculateDotVectorOuter((MemoryDataVector*ResultForgetGate), CalculateDerivativeLossRespectToCandidateState());
	}
	return ResultLToWHC;
}


PHVector ValueBasedRL::PH_Q_MGU::CalculateDerivativeLossRespectToBiasForget()
{
	PHVector ResultLToBF;
	if (InputDataVector.size() > 0 && MemoryDataVector.size() > 0)
	{
		ResultLToBF = CalculateDerivativeLossRespectToForgetGate();
	}
	return ResultLToBF;
}

PHVector ValueBasedRL::PH_Q_MGU::CalculateDerivativeLossRespectToBiasCandidate()
{
	PHVector ResultLToBC;
	if (InputDataVector.size() > 0 && MemoryDataVector.size() > 0)
	{
		ResultLToBC = CalculateDerivativeLossRespectToCandidateState();
	}
	return ResultLToBC;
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
 *
 *
 *
 */

ValueBasedRL::PH_QDNN::PH_QDNN()
{
	AdaptLearningRate = 0.1f;
	LayerID = 0;
	InputNodes = 1;
	OutputNodes = 1;
	StepPerUpdate = 1;
	ParameterMemory.Init(PH_Architecture::DNN, PathNameFile, AgentName, BlockName, NetworkName, LayerID);
}

void ValueBasedRL::PH_QDNN::SetPathParameterBackupFiles(const std::string& PathBackup)
{
	ParameterMemory.Init(PH_Architecture::DNN, PathBackup, AgentName, BlockName, NetworkName, LayerID);
}

void ValueBasedRL::PH_QDNN::InitialIdentity(PH_ActivationFunctionTypes ActivationType, PH_GradientType TypeGradient,
	PH_LossFunctionTypes TypeLoss, const std::string& PathNameFiles, const std::string& NameOfAgent,
	const std::string& BlockNames, const std::string& NetworkNames, const int LayerIDNum)
{
	PH_FFN_Layer::InitialIdentity(ActivationType, TypeGradient, TypeLoss, PathNameFiles, NameOfAgent, BlockNames,NetworkNames, LayerIDNum);
}

void ValueBasedRL::PH_QDNN::Init_DataDistribution(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates)
{
	PH_FFN_Layer::Init_DataDistribution(InputFeatureSizeNode, OutputSizeNode,BatchSize,NumStepsPerUpdates);
}

void ValueBasedRL::PH_QDNN::Init_DownloadParameterData(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates)
{
	PH_FFN_Layer::Init_DownloadParameterData(InputFeatureSizeNode, OutputSizeNode,BatchSize,NumStepsPerUpdates);
}

void ValueBasedRL::PH_QDNN::InputDataLayer(const PHVector& InputData)
{
	PH_FFN_Layer::InputDataLayer(InputData);
}

PHVector ValueBasedRL::PH_QDNN::ForwardPass()
{
	return PH_FFN_Layer::ForwardPass();
}

void ValueBasedRL::PH_QDNN::GradientLoss(const PHVector &Target, float AdaptationLearningRate,bool bIsOutputLayer)
{
	PH_FFN_Layer::GradientLoss(Target, AdaptationLearningRate,bIsOutputLayer);
	this->AdaptLearningRate = AdaptationLearningRate;
}

void ValueBasedRL::PH_QDNN::StoreAndWriteParameterMemory()
{
	ParameterMemory.StoreParameter(Weight, Bias);
}

void ValueBasedRL::PH_QDNN::ReceiveTunableParameter(const PH_QDNN& SourceValueModule)
{
	this->Weight = SourceValueModule.Weight;
	this->Bias = SourceValueModule.Bias;
}

void ValueBasedRL::PH_QDNN::TransferTunableParameter(PH_QDNN& DestValueModule)
{
	DestValueModule.Weight = this->Weight;
	DestValueModule.Bias = this->Bias;
}

void ValueBasedRL::PH_QDNN::SoftCopyReceive(const PH_QDNN& Source, float Alpha)
{
	this->Weight = CoreAccess->MatrixAddMatrix(CoreAccess->MatrixMultiplyWithNumber(Source.Weight, Alpha), CoreAccess->MatrixMultiplyWithNumber(this->Weight, (1.0f - Alpha)));
	this->Bias = ((Source.Bias*Alpha)+(this->Bias*(1.0f - Alpha)));
}

PHVector ValueBasedRL::PH_QDNN::CalculateLossRespectToInput()
{
	return PH_FFN_Layer::CalculateLossRespectToInput();
}

void ValueBasedRL::PH_QDNN::ClippingWeightData(float LowestClip, float HighestClip)
{
	//CLIPPING FOR WEIGHT
	for(int r=0;r<InputNodes;r++)
	{
		for(int c=0;c<OutputNodes;c++)
		{
			//Clipping
			if(Weight.GetElementOnIndex(r,c)<LowestClip)
			{
				Weight.SetElementOnIndex(r, c, LowestClip);
			} elif(Weight.GetElementOnIndex(r,c)>HighestClip)
			{
				Weight.SetElementOnIndex(r, c, HighestClip);
			} 
		}
	}
}

void ValueBasedRL::PH_QDNN::ClippingBiasData(float LowestClip, float HighestClip)
{
	//CLIPPING FOR BIAS
	for (int d = 0; d < OutputNodes; d++)
	{
		//Clipping
		if (Bias[d] < LowestClip)
		{
			Bias[d] = LowestClip;
		} elif(Bias[d] > HighestClip)
		{
			Bias[d]=HighestClip;
		}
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
 *
 *
 *
 *
 *
 *
 */
std::string PH_DuelingRQN::BlockName = std::string("");

PH_DuelingRQN::PH_DuelingRQN(int DenseLayersNumber)
{
	LastConsequence = 0;
	this->OutputSize = 2;
	//INITIAL DENSE LAYER APPLY
	this->DenseLayerNum = DenseLayersNumber;
	ActionPredictorModule.resize(DenseLayerNum);
	ValueStateModule.resize(DenseLayerNum);

	for (int counter = 0; counter < DenseLayerNum; counter++)
	{
		ActionPredictorModule[counter].Init_DataDistribution(2, 2,8, 2);
		ValueStateModule[counter].Init_DataDistribution(2, 2,8, 2);
	}
	ActionPredictorModule[DenseLayerNum - 1].SetActivationFunctionTypes(AF_Softmax);
}

void PH_DuelingRQN::Init(int FeatureInputSizeNode, int OutputSizeNode,int BatchSize,int StepForUpdate, const std::string &PathFiles,const std::string NameOfAgent,const std::string NameOfBlock)
{
	this->InputStates.resize(FeatureInputSizeNode);
	this->BlockName = NameOfBlock;
	this->OutputSize = OutputSizeNode;

	//INITIAL DENSE LAYER APPLY
	ActionPredictorModule.resize(DenseLayerNum);
	ValueStateModule.resize(DenseLayerNum);


	if (CheckParameterMemory(PathFiles,NameOfAgent,NameOfBlock)) {
		ActionPredictorModule[0].InitialIdentity(AF_Linear,GradDescent,LF_MSE,PathFiles, NameOfAgent, NameOfBlock, "APM", 0);
		ActionPredictorModule[0].Init_DataDistribution(FeatureInputSizeNode, OutputSizeNode,BatchSize,StepForUpdate);

		ValueStateModule[0].InitialIdentity(AF_Linear,GradDescent,LF_MSE,PathFiles,NameOfAgent,NameOfBlock,"VSM",0);
		ValueStateModule[0].Init_DataDistribution(FeatureInputSizeNode, OutputSizeNode,BatchSize,StepForUpdate);
		//If not have save file or none save data
		for (int counter = 1; counter < DenseLayerNum; counter++)
		{
			ActionPredictorModule[counter].InitialIdentity(AF_Linear,GradDescent,LF_MSE,PathFiles,NameOfAgent,NameOfBlock,"APM",counter);
			ActionPredictorModule[counter].Init_DataDistribution(OutputSizeNode, OutputSizeNode,BatchSize,StepForUpdate);

			ValueStateModule[counter].InitialIdentity(AF_Linear,GradDescent,LF_MSE,PathFiles,NameOfAgent,NameOfBlock,"VSM",counter);
			ValueStateModule[counter].Init_DataDistribution(OutputSizeNode, OutputSizeNode,BatchSize,StepForUpdate);
		}
		ActionPredictorModule[DenseLayerNum-1].InitialIdentity(AF_Softmax, GradDescent, LF_CategoryEntropy, PathFiles, NameOfAgent, NameOfBlock, "APM", DenseLayerNum-1);
		ActionPredictorModule[DenseLayerNum-1].Init_DataDistribution(OutputSizeNode, OutputSizeNode, BatchSize, StepForUpdate);

		//Value state module must be have 1 output nodes only in regression mode
		ValueStateModule[DenseLayerNum - 1].Init_DataDistribution(OutputSizeNode, 1,BatchSize,StepForUpdate);


		//Downloading parameter data from previous training session
		ActionPredictorModule[0].Init_DownloadParameterData(FeatureInputSizeNode, OutputSizeNode,BatchSize,StepForUpdate);
		ValueStateModule[0].Init_DownloadParameterData(FeatureInputSizeNode, OutputSizeNode,BatchSize,StepForUpdate);
		for(int counter=1;counter<DenseLayerNum;counter++)
		{
			ActionPredictorModule[counter].Init_DownloadParameterData(OutputSizeNode, OutputSizeNode,BatchSize,StepForUpdate);
			ValueStateModule[counter].Init_DownloadParameterData(OutputSizeNode, OutputSizeNode,BatchSize,StepForUpdate);
		}
		ValueStateModule[DenseLayerNum-1].Init_DownloadParameterData(OutputSizeNode, 1,BatchSize,StepForUpdate);

		std::cout << std::endl << "FINISHED READ MEMORY PARAMETER "<<NameOfBlock;
	} else
	{
		ActionPredictorModule[0].InitialIdentity(AF_Linear, GradDescent, LF_MSE, PathFiles, NameOfAgent, NameOfBlock, "APM", 0);
		ActionPredictorModule[0].Init_DataDistribution(FeatureInputSizeNode, OutputSizeNode, BatchSize, StepForUpdate);

		ValueStateModule[0].InitialIdentity(AF_Linear, GradDescent, LF_MSE, PathFiles, NameOfAgent, NameOfBlock, "VSM", 0);
		ValueStateModule[0].Init_DataDistribution(FeatureInputSizeNode, OutputSizeNode, BatchSize, StepForUpdate);
		//If not have save file or none save data
		for (int counter = 1; counter < DenseLayerNum; counter++)
		{
			ActionPredictorModule[counter].InitialIdentity(AF_Linear, GradDescent, LF_MSE, PathFiles, NameOfAgent, NameOfBlock, "APM", counter);
			ActionPredictorModule[counter].Init_DataDistribution(OutputSizeNode, OutputSizeNode, BatchSize, StepForUpdate);

			ValueStateModule[counter].InitialIdentity(AF_Linear, GradDescent, LF_MSE, PathFiles, NameOfAgent, NameOfBlock, "VSM", counter);
			ValueStateModule[counter].Init_DataDistribution(OutputSizeNode, OutputSizeNode, BatchSize, StepForUpdate);
		}
		ActionPredictorModule[DenseLayerNum - 1].InitialIdentity(AF_Softmax, GradDescent, LF_CategoryEntropy, PathFiles, NameOfAgent, NameOfBlock, "APM", DenseLayerNum - 1);
		ActionPredictorModule[DenseLayerNum - 1].Init_DataDistribution(OutputSizeNode, OutputSizeNode, BatchSize, StepForUpdate);

		//Value state module must be have 1 output nodes only in regression mode
		ValueStateModule[DenseLayerNum - 1].Init_DataDistribution(OutputSizeNode, 1, BatchSize, StepForUpdate);
	}
}


void PH_DuelingRQN::ForwardPropagation()
{
	for (int counter = 0; counter < DenseLayerNum; counter++)
	{
		if (counter > 0)
		{
			ActionPredictorModule[counter].InputDataLayer(ActionPredictorModule[counter - 1].ForwardPass(), ActionPredictorModule[counter - 1].CalculateHiddenState());
			ValueStateModule[counter].InputDataLayer(ValueStateModule[counter - 1].ForwardPass());
		}
		else
		{
			ActionPredictorModule[0].InputDataLayer(InputStates);
			ValueStateModule[0].InputDataLayer(InputStates);
		}
	}
}

bool PH_DuelingRQN::CheckParameterMemory(const std::string &NameFile,const std::string &AgentNameCheck,const std::string &BlockNamesCheck)
{
	if(std::filesystem::exists(NameFile))
	{
		std::string fill;
		std::fstream stream(NameFile);
		copy(std::istream_iterator<char>{ stream >> std::noskipws }, {}, back_inserter(fill));
		if(Contains(fill,(AgentNameCheck+"_"+BlockNamesCheck)))
		{
			return true;
		}
	}
	return false;
}


PHVector PH_DuelingRQN::GenerateQ_Forward()
{
	ForwardPropagation();
	const PHVector ValueNet = ValueStateModule[DenseLayerNum - 1].ForwardPass();
	const PHVector AdvantageNet = ActionPredictorModule[DenseLayerNum - 1].ForwardPass();

	const PHVector ResultActionAdvantages = ValueNet + AdvantageNet - ((1.0f / AdvantageNet.size()) * (AdvantageNet.GetTotalSum()));

	return ResultActionAdvantages;
}


void PH_DuelingRQN::BackwardPass(const float TemporalDifferenceError,const float AdaptationLearningRate, const float Consequence)
{
	this->LastConsequence = Consequence;
	//PREPARING EMPTY VECTOR WITH VALUE 1 FOR INPUT BACKPROPAGATION HIDDEN STATE MEMORY. BECAUSE LAST LAYER DON'T HAVE HIDDEN STATE BACKPROP DATA.
	PHVector HS_StableBackprop(OutputSize);
	HS_StableBackprop.SetAllDataWith(1.0f);


	PHVector ActionPredictedTD(OutputSize);
	ActionPredictedTD.SetAllDataWith(TemporalDifferenceError);
	ActionPredictorModule[DenseLayerNum - 1].GradientLoss(ActionPredictedTD, HS_StableBackprop, AdaptationLearningRate,true);

	ValueStateModule[DenseLayerNum - 1].GradientLoss(PHVector({TemporalDifferenceError}),AdaptationLearningRate,true);

	if (ValueStateModule[DenseLayerNum - 1].IsTimeForUpdateParameter() && ActionPredictorModule[DenseLayerNum-1].IsTimeForUpdateParameter()) {
		for (int counter = DenseLayerNum - 2; counter >= 0; counter--)
		{
			ActionPredictorModule[counter].GradientLoss(ActionPredictorModule[counter + 1].CalculateLossRespectToInput(), ActionPredictorModule[counter + 1].CalculateLossRespectToPrevHiddenState(), AdaptationLearningRate, false);
			ValueStateModule[counter].GradientLoss(ValueStateModule[counter + 1].CalculateLossRespectToInput(),AdaptationLearningRate, false);
		}
	}

	//Check clipping
	for(int i=0;i<DenseLayerNum;i++)
	{
		//APM Clipping
		ActionPredictorModule[i].ClippingWeightData(-WeightClipping, WeightClipping);
		ActionPredictorModule[i].ClippingBiasData(-BiasClipping, BiasClipping);

		//VSM Clipping
		ValueStateModule[i].ClippingWeightData(-WeightClipping, WeightClipping);
		ValueStateModule[i].ClippingBiasData(-BiasClipping, BiasClipping);
	}
}

void PH_DuelingRQN::UpdateStates(const PHVector& NewState)
{
	if(InputStates.size()==NewState.size())
	{
		InputStates = NewState;
	} else
	{
		wchar_t buf[180];
		_snwprintf_s(buf, 179, L"Size input and setup not match,the size New data is (%i) and Setup is (%i)", NewState.GetSize(), InputStates.GetSize());
		MessageBox(NULL, buf, TEXT("DuelingRQN module"), MB_OK);
	}
}

void PH_DuelingRQN::SetPathParameterBackupFiles(const std::string& PathBackup)
{
	for(int i=0;i<DenseLayerNum;i++)
	{
		ActionPredictorModule[i].SetPathParameterBackupFiles(PathBackup);
		ValueStateModule[i].SetPathParameterBackupFiles(PathBackup);
	}
}

void PH_DuelingRQN::ReceiveTunableParameter(const PH_DuelingRQN& SourceNetwork)
{
	for (int i = 0; i < DenseLayerNum; i++) {
		this->ActionPredictorModule[i].ReceiveTunableParameter(SourceNetwork.ActionPredictorModule[i]);
		this->ValueStateModule[i].ReceiveTunableParameter(SourceNetwork.ValueStateModule[i]);
	}
}

void PH_DuelingRQN::TransferTunableParameter(PH_DuelingRQN& DestinationNetwork)
{
	for (int i = 0; i < DenseLayerNum; i++) {
		this->ActionPredictorModule[i].TransferTunableParameter(DestinationNetwork.ActionPredictorModule[i]);
		this->ValueStateModule[i].TransferTunableParameter(DestinationNetwork.ValueStateModule[i]);
	}
	DestinationNetwork.InputStates = this->InputStates;
}

void PH_DuelingRQN::SoftCopyReceive(const PH_DuelingRQN& Source, float Alpha)
{
	for (int i = 0; i < DenseLayerNum; i++) {
		this->ActionPredictorModule[i].SoftCopyReceive(Source.ActionPredictorModule[i],Alpha);
		this->ValueStateModule[i].SoftCopyReceive(Source.ValueStateModule[i], Alpha);
	}
	this->InputStates = Source.InputStates;
}

void PH_DuelingRQN::StoreAndWriteParameterMemory()
{
	for (int i = 0; i < DenseLayerNum; i++)
	{
		this->ActionPredictorModule[i].StoreAndWriteParameterMemory();
		this->ValueStateModule[i].StoreAndWriteParameterMemory();

		//Make bar progress
		if (i % 3 == 0) {
			std::cout << "-/" << std::to_string(static_cast<int>((static_cast<float>(i) * 100.0f) / static_cast<float>(DenseLayerNum))) << "% /";
		}
	}
}

void PH_DuelingRQN::LoadBackupParameterDataMemory()
{
	for(int i=0;i<DenseLayerNum;i++)
	{
		ActionPredictorModule[i].LoadBackupParameterData();
		ValueStateModule[i].LoadBackupParameterData();
	}
}

void PH_DuelingRQN::SetClippingParameter(float WeightClip, float BiasClip)
{
	this->WeightClipping = WeightClip;
	this->BiasClipping = BiasClip;
}

float PH_DuelingRQN::GetTotalLossError() const
{
	return ActionPredictorModule[DenseLayerNum - 1].GetTotalLossError() + ValueStateModule[DenseLayerNum - 1].GetTotalLossError();
}

int PH_DuelingRQN::GetTotalNumberParameters() const
{
	int NumberTotal = 0;
	for(int i=0;i<DenseLayerNum;i++)
	{
		NumberTotal += ActionPredictorModule[i].GetTotalNumberParameters();
		NumberTotal += ValueStateModule[i].GetTotalNumberParameters();
	}
	return NumberTotal;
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
 *
 *
 *
 *
 */








PH_Critic3Pairing::PH_Critic3Pairing(int NumDenseCritic)
{
	FirstCriticNetwork = PH_DuelingRQN(NumDenseCritic);
	SecondCriticNetwork = PH_DuelingRQN(NumDenseCritic);
	ThirdCriticNetwork = PH_DuelingRQN(NumDenseCritic);
}

void PH_Critic3Pairing::Init(int InputNodeSize, int OutputNodeSize, int BatchSize, int StepForUpdate, const std::string& PathBackupFile, const std::string& NameOfAgent, const std::string& BlockName)
{
	FirstCriticNetwork.Init(InputNodeSize, OutputNodeSize, BatchSize, StepForUpdate, PathBackupFile, NameOfAgent, BlockName + "FirstCritic");
	SecondCriticNetwork.Init(InputNodeSize, OutputNodeSize, BatchSize, StepForUpdate, PathBackupFile, NameOfAgent, BlockName + "SecondCritic");
	ThirdCriticNetwork.Init(InputNodeSize, OutputNodeSize, BatchSize, StepForUpdate, PathBackupFile, NameOfAgent, BlockName + "ThirdCritic");
}

void PH_Critic3Pairing::InputDataToModule(const PHVector& NewData)
{
	FirstCriticNetwork.UpdateStates(NewData);
	SecondCriticNetwork.UpdateStates(NewData);
	ThirdCriticNetwork.UpdateStates(NewData);
}

std::tuple<PHVector, PHVector, PHVector> PH_Critic3Pairing::GenerateQ_Forward()
{
	return std::make_tuple(FirstCriticNetwork.GenerateQ_Forward(), SecondCriticNetwork.GenerateQ_Forward(), ThirdCriticNetwork.GenerateQ_Forward());
}

void PH_Critic3Pairing::BackwardPass(const float TemporalDifferenceError, float AdaptationLearningRate, const float Consequence)
{
	FirstCriticNetwork.BackwardPass(TemporalDifferenceError, AdaptationLearningRate, Consequence);
	SecondCriticNetwork.BackwardPass(TemporalDifferenceError, AdaptationLearningRate, Consequence);
	ThirdCriticNetwork.BackwardPass(TemporalDifferenceError, AdaptationLearningRate, Consequence);
}

void PH_Critic3Pairing::SetPathParameterBackupFiles(const std::string& PathBackup)
{
	FirstCriticNetwork.SetPathParameterBackupFiles(PathBackup);
	SecondCriticNetwork.SetPathParameterBackupFiles(PathBackup);
	ThirdCriticNetwork.SetPathParameterBackupFiles(PathBackup);
}

void PH_Critic3Pairing::ReceiveTunableParameter(const PH_Critic3Pairing& SourceNetwork)
{
	FirstCriticNetwork.ReceiveTunableParameter(SourceNetwork.FirstCriticNetwork);
	SecondCriticNetwork.ReceiveTunableParameter(SourceNetwork.SecondCriticNetwork);
	ThirdCriticNetwork.ReceiveTunableParameter(SourceNetwork.ThirdCriticNetwork);
}

void PH_Critic3Pairing::ReceiveTunableParameter(const PH_DuelingRQN& SourceNet)
{
	FirstCriticNetwork.ReceiveTunableParameter(SourceNet);
	SecondCriticNetwork.ReceiveTunableParameter(SourceNet);
	ThirdCriticNetwork.ReceiveTunableParameter(SourceNet);
}

void PH_Critic3Pairing::TransferTunableParameter(PH_Critic3Pairing& DestinationNetwork)
{
	FirstCriticNetwork.TransferTunableParameter(DestinationNetwork.FirstCriticNetwork);
	SecondCriticNetwork.TransferTunableParameter(DestinationNetwork.SecondCriticNetwork);
	ThirdCriticNetwork.TransferTunableParameter(DestinationNetwork.ThirdCriticNetwork);
}

void PH_Critic3Pairing::SoftCopyReceive(const PH_Critic3Pairing& Source, float Alpha)
{
	FirstCriticNetwork.SoftCopyReceive(Source.FirstCriticNetwork, Alpha);
	SecondCriticNetwork.SoftCopyReceive(Source.SecondCriticNetwork, Alpha);
	ThirdCriticNetwork.SoftCopyReceive(Source.ThirdCriticNetwork, Alpha);
}

void PH_Critic3Pairing::SoftCopyReceive(const PH_DuelingRQN& Source, float Alpha)
{
	FirstCriticNetwork.SoftCopyReceive(Source, Alpha);
	SecondCriticNetwork.SoftCopyReceive(Source, Alpha);
	ThirdCriticNetwork.SoftCopyReceive(Source, Alpha);
}

void PH_Critic3Pairing::StoreAndWriteParameterMemory()
{
	FirstCriticNetwork.StoreAndWriteParameterMemory();
	SecondCriticNetwork.StoreAndWriteParameterMemory();
	ThirdCriticNetwork.StoreAndWriteParameterMemory();
}

void PH_Critic3Pairing::LoadBackupParameterDataMemory()
{
	FirstCriticNetwork.LoadBackupParameterDataMemory();
	SecondCriticNetwork.LoadBackupParameterDataMemory();
	ThirdCriticNetwork.LoadBackupParameterDataMemory();
}

std::tuple<PH_DuelingRQN, float> PH_Critic3Pairing::GetMinimumQ_Function(int IndexAction)
{
	float Q1 = FirstCriticNetwork.GenerateQ_Forward()[IndexAction];
	float Q2 = SecondCriticNetwork.GenerateQ_Forward()[IndexAction];
	float Q3 = ThirdCriticNetwork.GenerateQ_Forward()[IndexAction];

	const bool minQ1 = (Q1 < Q2) && (Q1 < Q3);
	const bool minQ2 = (Q2 < Q1) && (Q2 < Q3);
	const bool minQ3 = (Q3 < Q1) && (Q3 < Q2);

	if (minQ1 == true && minQ2 == false && minQ3 == false)
	{
		return std::make_tuple(FirstCriticNetwork, Q1);
	} elif(minQ2 && !minQ1 && !minQ3)
	{
		return std::make_tuple(SecondCriticNetwork, Q2);
	} elif(minQ3 && !minQ1 && !minQ2)
	{
		return std::make_tuple(ThirdCriticNetwork, Q3);
	}
	return {};
}



/*
 *
 *
 *
 *
 *
 *
 */


PH_MiniRainbowDQN::PH_MiniRainbowDQN(int NumDenseLayer,int BatchSize)
{
	MainModule = PH_DuelingRQN(NumDenseLayer);
	TargetModule = PH_Critic3Pairing(NumDenseLayer);
	LastReward = 0;
	Decay = 0.98f;
	LastAdaptiveLearningRate = 0.2f;
	this->BatchSizeData = BatchSize;
}

std::tuple<PHMatrix2D, PHMatrix2D> PH_MiniRainbowDQN::SearchMinimum_Q_Value(std::tuple<PHMatrix2D, PHMatrix2D, PHMatrix2D> FirstTuple,std::tuple<PHMatrix2D, PHMatrix2D, PHMatrix2D> SecondTuple) const
{
	//With 3 critic network can create 6 possibility combination
	PHMatrix2D Combination1 = CoreAccess->MatrixSubtractMatrix(std::get<0>(FirstTuple), std::get<1>(SecondTuple));
	PHMatrix2D Combination2 = CoreAccess->MatrixSubtractMatrix(std::get<0>(FirstTuple), std::get<2>(SecondTuple));
	PHMatrix2D Combination3 = CoreAccess->MatrixSubtractMatrix(std::get<1>(FirstTuple), std::get<0>(SecondTuple));
	PHMatrix2D Combination4 = CoreAccess->MatrixSubtractMatrix(std::get<1>(FirstTuple), std::get<2>(SecondTuple));
	PHMatrix2D Combination5 = CoreAccess->MatrixSubtractMatrix(std::get<2>(FirstTuple), std::get<0>(SecondTuple));
	PHMatrix2D Combination6 = CoreAccess->MatrixSubtractMatrix(std::get<2>(FirstTuple), std::get<1>(SecondTuple));

	std::tuple<PHMatrix2D, PHMatrix2D> Result = std::make_tuple(std::get<0>(FirstTuple), std::get<1>(SecondTuple));
	if (Combination2.TotalSumOfAllElement() < CoreAccess->MatrixMultiplyMatrix(std::get<0>(Result), std::get<1>(Result)).TotalSumOfAllElement())
	{
		Result = std::make_tuple(std::get<0>(FirstTuple), std::get<2>(SecondTuple));
	} elif(Combination3.TotalSumOfAllElement() < CoreAccess->MatrixMultiplyMatrix(std::get<0>(Result), std::get<1>(Result)).TotalSumOfAllElement())
	{
		Result = std::make_tuple(std::get<1>(FirstTuple), std::get<0>(SecondTuple));
	} elif(Combination4.TotalSumOfAllElement() < CoreAccess->MatrixMultiplyMatrix(std::get<0>(Result), std::get<1>(Result)).TotalSumOfAllElement())
	{
		Result = std::make_tuple(std::get<1>(FirstTuple), std::get<2>(SecondTuple));
	} elif(Combination5.TotalSumOfAllElement() < CoreAccess->MatrixMultiplyMatrix(std::get<0>(Result), std::get<1>(Result)).TotalSumOfAllElement())
	{
		Result = std::make_tuple(std::get<2>(FirstTuple), std::get<0>(SecondTuple));
	} elif(Combination6.TotalSumOfAllElement() < CoreAccess->MatrixMultiplyMatrix(std::get<0>(Result), std::get<1>(Result)).TotalSumOfAllElement())
	{
		Result = std::make_tuple(std::get<2>(FirstTuple), std::get<1>(SecondTuple));
	}
	return Result;
}

bool PH_MiniRainbowDQN::CheckAvailableMemory(const std::string& PathOfFile, const std::string& AgentNameCheck) const
{
	if (std::filesystem::exists(PathOfFile))
	{
		std::string fill;
		std::fstream stream(PathOfFile);
		copy(std::istream_iterator<char>{ stream >> std::noskipws }, {}, back_inserter(fill));
		if (Contains(fill, (AgentNameCheck)))
		{
			return true;
		}
	}
	return false;
}

void PH_MiniRainbowDQN::BackwardPass(const PHVector& NextState, float Consequence,float WeightPrioritized)
{
	//TAHAP INI MERUPAKAN PERSIAPAN SEBELUM BACKPROP
	this->CurrentProcess = BackwardPropagation;
	LastAdaptiveLearningRate = WeightPrioritized*CorePH::ClampNumber((0.1f - 0.1f * ActModule->SigmoidActivationFunction(Consequence - (AccumulatedConsequence / static_cast<float>(TotalIteration)))), 0.001f, 0.1f);
	AccumulatedConsequence += Consequence;

	//NEXT STATE AKAN DIMASUKKAN KE JARINGAN MAIN MODULE UNTUK SIMULASI TINDAKAN YANG BARU
	MainModule.UpdateStates(NextState);
	const PHVector ResultTempAction = MainModule.GenerateQ_Forward();

	//TINDAKAN BARU AKAN DIGABUNG DENGAN NEXT STATE LALU DIINPUT KE JARINGAN TARGET CRITIC/TARGET Q
	TargetModule.InputDataToModule(NextState);

	//JARINGAN TARGET CRITIC AKAN MENGHASILKAN BEBERAPA NILAI Q, AKAN DIPILIH AKSI BERDASARKAN JARINGAN MAIN KEMUDIAN DIAMBIL NILAI TERKECIL DIANTARANYA
	ResultQ_Target = std::get<1>(TargetModule.GetMinimumQ_Function(ResultTempAction.ArgMax()));


	//PERHITUNGAN TEMPORAL DIFFERENCE ERROR MENGGUNAKAN TAMBAHAN ENTROPY. ENTROPY DIDASARKAN PADA TINDAKAN YANG DIAMBIL
	const float TemporalDifferenceError = (Consequence + (Decay * ResultQ_Target) - ResultQ_Value);
	this->LastTemporalDifferenceError = TemporalDifferenceError;

	//MEMULAI UPDATE UNTUK JARINGAN MAIN
	MainModule.BackwardPass(TemporalDifferenceError, LastAdaptiveLearningRate, Consequence);

	//MEMULAI SOFT COPY DARI JARINGAN CRITIC UTAMA KE JARINGAN CRITIC TARGET
	TargetModule.SoftCopyReceive(MainModule, 1.0f / static_cast<float>(IterationCopyWeightEvery));
}

void PH_MiniRainbowDQN::ForwardPass(const PHVector& NewState)
{
	//Test input size of new state
	if (InputStates.GetSize() == NewState.GetSize())
	{
		if (InputStates.Compare(NewState) == false) {
			InputStates = NewState;
		}
	}
	else
	{
		wchar_t buf[180];
		_snwprintf_s(buf, 179, L"Size input and setup not match,the size New data is (%i) and Setup is (%i)", NewState.GetSize(), InputStates.GetSize());
		MessageBox(NULL, buf, TEXT("Advanced A2C module"), MB_OK);
	}


	MainModule.UpdateStates(InputStates);
	ResultForwardPassAction = LastNoiseLayer.Process(InputStates,MainModule.GenerateQ_Forward());
	ResultQ_Value = ResultForwardPassAction[ResultForwardPassAction.ArgMax()];
}

float PH_MiniRainbowDQN::CalculateTemporalDifferenceError(const PHVector& CurrentState, const PHVector& NextState,float Consequence)
{
	MainModule.UpdateStates(CurrentState);
	const PHVector QBefore=MainModule.GenerateQ_Forward();

	//NEXT STATE AKAN DIMASUKKAN KE JARINGAN MAIN MODULE UNTUK SIMULASI TINDAKAN YANG BARU
	MainModule.UpdateStates(NextState);
	const PHVector ResultTempAction = MainModule.GenerateQ_Forward();

	//TINDAKAN BARU AKAN DIGABUNG DENGAN NEXT STATE LALU DIINPUT KE JARINGAN TARGET CRITIC/TARGET Q
	TargetModule.InputDataToModule(NextState);

	//JARINGAN TARGET CRITIC AKAN MENGHASILKAN BEBERAPA NILAI Q, AKAN DIPILIH AKSI BERDASARKAN JARINGAN MAIN KEMUDIAN DIAMBIL NILAI TERKECIL DIANTARANYA
	const float QTar = std::get<1>(TargetModule.GetMinimumQ_Function(ResultTempAction.ArgMax()));


	//PERHITUNGAN TEMPORAL DIFFERENCE ERROR 
	return (Consequence + (Decay * QTar) - QBefore[QBefore.ArgMax()]);
}


void PH_MiniRainbowDQN::Init(int FeatureInputSizeNode, int OutputSizeNode, int StepForUpdate, float DecayNum, int IterationCopyWeight, int BackupIterationNum, const std::string& PathParameterMem, const std::string& PathExperienceMem, const std::string& NameOfAgent)
{
	this->InputStates.resize(FeatureInputSizeNode);
	this->Decay = DecayNum;
	this->IterationCopyWeightEvery = IterationCopyWeight;
	this->BackupIteration = BackupIterationNum;
	this->LastAdaptiveLearningRate = 0.2f;
	this->PathExperienceFiles = PathExperienceMem;

	//INISIALISASI JARINGAN CRITIC UTAMA DAN TARGET DISUSUL DENGAN COPY PARAMETER JARINGAN CRITIC UTAMA KE TARGET
	MainModule.Init(FeatureInputSizeNode , OutputSizeNode, BatchSizeData, StepForUpdate, PathParameterMem, NameOfAgent, "MainModule");
	TargetModule.Init(FeatureInputSizeNode , OutputSizeNode, BatchSizeData, StepForUpdate, PathParameterMem, NameOfAgent, "TargetModule");
	LastNoiseLayer = PH_NoiseLayer(FeatureInputSizeNode, OutputSizeNode);

	//CHECK REPLAY BUFFER MEMORY IS AVAILABLE?
	if (CheckAvailableMemory(PathExperienceMem, NameOfAgent))
	{
		MemoryReplayBuffer.LoadExperienceMemoryFromFile(PathExperienceMem, NameOfAgent);
	}
}

void PH_MiniRainbowDQN::SetBackupIterationParameter(int BackupIterationNum)
{
	this->BackupIteration = BackupIterationNum;
}

void PH_MiniRainbowDQN::SetPolyakIterationCopy(int IterationCopyEvery)
{
	this->IterationCopyWeightEvery = IterationCopyEvery;
}

int PH_MiniRainbowDQN::Predict(const PHVector& NewState)
{
	//Test input size of new state
	if (InputStates.GetSize() == NewState.GetSize())
	{
		if (InputStates.Compare(NewState) == false) {
			InputStates = NewState;
		}
	}
	else
	{
		wchar_t buf[180];
		_snwprintf_s(buf, 179, L"Size input and setup not match,the size New data is (%i) and Setup is (%i)", NewState.GetSize(), InputStates.GetSize());
		MessageBox(NULL, buf, TEXT("Mini Rainbow module"), MB_OK);
	}

	MainModule.UpdateStates(InputStates);
	ResultForwardPassAction = LastNoiseLayer.Process(InputStates,MainModule.GenerateQ_Forward());
	ResultQ_Value = ResultForwardPassAction[ResultForwardPassAction.ArgMax()];
	//INCREASE ITERATION NUMBER
	TotalIteration += 1;
	LastNoiseLayer.SetMagnitudeNoiseChange(0.0f, TotalStochasticStep);
	std::cout << std::endl << MainModule.GenerateQ_Forward().ToString();
	return ResultForwardPassAction.ArgMax();
}

void PH_MiniRainbowDQN::Learn(const PHVector& NextState, float Consequence)
{
	//TAHAP MENYIMPAN EXPERIENCE KE MEMORY
	MemoryReplayBuffer.SubmitMemoryExperience(InputStates, ResultForwardPassAction.ArgMax(),CalculateTemporalDifferenceError(InputStates,NextState,Consequence), Consequence, NextState);

	//MENGECEK APAKAH REPLAY MEMORY SUDAH TERISI
	if (MemoryReplayBuffer.TotalUsedExperienceMemory() > (BatchSizeData + 2)) {
		//MELAKUKAN TRAINING SEBANYAK BACTH SIZE DATA YAITU FORWARD DAN BACKWARD SEBANYAK BATCH SIZE
		const std::vector<MemorySystem::PHExperienceMemory> ReplayBatches = MemoryReplayBuffer.GetPrioritizedReplayExperience(BatchSizeData);
		for (MemorySystem::PHExperienceMemory GetExpMem : ReplayBatches)
		{
			ForwardPass(GetExpMem.InputState);
			BackwardPass(GetExpMem.NextState, GetExpMem.Consequence, powf((1.0f / static_cast<float>(BatchSizeData)) * (1.0f / GetExpMem.ProbabilityPrior), 0.8f));
		}
	}
	else
	{
		BackwardPass(NextState, Consequence,(1.0f/static_cast<float>(BatchSizeData)));
	}


	/*BACKUP PARAMETER PROCESS*/
	if (TotalIteration % BackupIteration == 0) {
		std::cout << std::endl << "Don't Turn off network when this process running ";
		//Set type process
		this->CurrentProcess = BackupParameter;

		const auto start = std::chrono::steady_clock::now();
		//Storing data parameter for target network
		MainModule.StoreAndWriteParameterMemory();

		TargetModule.StoreAndWriteParameterMemory();
		//Set type process
		this->CurrentProcess = BackupExperienceReplay;

		MemoryReplayBuffer.SaveExperienceMemoryToFile(PathExperienceFiles, AgentNames);
		BackupParameterDataTime = std::chrono::steady_clock::now() - start;
		std::cout << std::endl << BackupParameterDataTime.count();
	}
}


void PH_MiniRainbowDQN::SetPathParameterBackupFiles(const std::string& PathBackup)
{
	MainModule.SetPathParameterBackupFiles(PathBackup);
	TargetModule.SetPathParameterBackupFiles(PathBackup);
}

void PH_MiniRainbowDQN::SetPathExperienceReplayFiles(const std::string& PathBackup)
{
	this->PathExperienceFiles = PathBackup;
}

void PH_MiniRainbowDQN::ReceiveTunableParameter(const PH_MiniRainbowDQN& SourceNetwork)
{
	MainModule.ReceiveTunableParameter(SourceNetwork.MainModule);
	TargetModule.ReceiveTunableParameter(SourceNetwork.TargetModule);
}

void PH_MiniRainbowDQN::TransferTunableParameter(PH_MiniRainbowDQN& DestinationNetwork)
{
	MainModule.TransferTunableParameter(DestinationNetwork.MainModule);
	TargetModule.TransferTunableParameter(DestinationNetwork.TargetModule);
}

void PH_MiniRainbowDQN::SoftCopyReceive(const PH_MiniRainbowDQN& Source, float Alpha)
{
	MainModule.SoftCopyReceive(Source.MainModule, Alpha);
	TargetModule.SoftCopyReceive(Source.TargetModule, Alpha);
}

void PH_MiniRainbowDQN::StoreAndWriteParameterMemory()
{
	MainModule.StoreAndWriteParameterMemory();
	TargetModule.StoreAndWriteParameterMemory();
}

void PH_MiniRainbowDQN::LoadBackupDataMemory()
{
	MainModule.LoadBackupParameterDataMemory();
	TargetModule.LoadBackupParameterDataMemory();
	MemoryReplayBuffer.LoadExperienceMemoryFromFile(PathExperienceFiles, AgentNames);
}

void PH_MiniRainbowDQN::ResetReinforcementLearningParameter()
{
	LastNoiseLayer.SetMagnitudeNoise(StochasticMaxMagnitude);
	this->LastReward = 0;
	this->TotalIteration = 0;
}

void PH_MiniRainbowDQN::SetClippingParameter(float WeightClip, float BiasClip)
{
	this->WeightClipping = WeightClip;
	this->BiasClipping = BiasClip;
}

void PH_MiniRainbowDQN::SetAsStochastic(bool bIsStochastic, int ForHowManyIteration)
{
	if (bIsStochastic)
	{
		LastNoiseLayer.SetMagnitudeNoise(StochasticMaxMagnitude);
		TotalStochasticStep = ForHowManyIteration;
	}
	else
	{
		LastNoiseLayer.SetMagnitudeNoise(0.0f);
	}
}


float PH_MiniRainbowDQN::GetLossMainNetwork() const
{
	return MainModule.GetTotalLossError();
}

float PH_MiniRainbowDQN::GetMeanLossTargetNet() const
{
	return (TargetModule.GetLossFirstCritic() + TargetModule.GetLossSecondCritic() + TargetModule.GetLossThirdCritic()) / 3.0;
}

int PH_MiniRainbowDQN::GetTotalNumberParameters() const
{
	return (MainModule.GetTotalNumberParameters()+TargetModule.GetTotalNumberParameters());
}














/*
 *
 *
 *
 * ---------------------------------------------------------------------POLICY GRADIENT-------------------------------------------------------
 *
 *
 */

PolicyGradientRL::PH_PGDNN::PH_PGDNN()
{
	AdaptLearningRate = 0.1f;
	LayerID = 0;
	InputNodes = 1;
	OutputNodes = 1;
	StepPerUpdate = 1;
	ParameterMemory.Init(PH_Architecture::DNN, PathNameFile, AgentName, BlockName, NetworkName, LayerID);
}

void PolicyGradientRL::PH_PGDNN::SetPathParameterBackupFiles(const std::string& PathBackup)
{
	ParameterMemory.Init(PH_Architecture::DNN, PathBackup, AgentName, BlockName, NetworkName, LayerID);
}

void PolicyGradientRL::PH_PGDNN::InitialIdentity(PH_ActivationFunctionTypes ActivationType,
	PH_GradientType TypeGradient, PH_LossFunctionTypes TypeLoss, const std::string& PathNameFiles,
	const std::string& NameOfAgent, const std::string& BlockNames, const std::string& NetworkNames,const int LayerIDNum)
{
	PH_FFN_Layer::InitialIdentity(ActivationType, TypeGradient, TypeLoss, PathNameFiles, NameOfAgent, BlockNames,NetworkNames, LayerIDNum);
}

void PolicyGradientRL::PH_PGDNN::Init_DataDistribution(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates)
{
	PH_FFN_Layer::Init_DataDistribution(InputFeatureSizeNode, OutputSizeNode,BatchSize,NumStepsPerUpdates);
}

void PolicyGradientRL::PH_PGDNN::Init_DownloadParameterData(int InputFeatureSizeNode,int OutputSizeNode,int BatchSize, int NumStepsPerUpdates)
{
	PH_FFN_Layer::Init_DownloadParameterData(InputFeatureSizeNode, OutputSizeNode,BatchSize,NumStepsPerUpdates);
}

void PolicyGradientRL::PH_PGDNN::InputDataLayer(const PHVector& InputData)
{
	PH_FFN_Layer::InputDataLayer(InputData);
}

PHVector PolicyGradientRL::PH_PGDNN::ForwardPass()
{
	return PH_FFN_Layer::ForwardPass();
}

void PolicyGradientRL::PH_PGDNN::GradientLoss(const PHVector& Target, float AdaptationLearningRate,bool bIsOutputLayer)
{
	PH_FFN_Layer::GradientLoss(Target, AdaptationLearningRate,bIsOutputLayer);
	this->AdaptLearningRate = AdaptationLearningRate;
}




void PolicyGradientRL::PH_PGDNN::StoreAndWriteParameterMemory()
{
	ParameterMemory.StoreParameter(Weight, Bias);
}

void PolicyGradientRL::PH_PGDNN::ReceiveTunableParameter(const PH_PGDNN& SourceValueModule)
{
	this->Weight = SourceValueModule.Weight;
	this->Bias = SourceValueModule.Bias;
}

void PolicyGradientRL::PH_PGDNN::TransferTunableParameter(PH_PGDNN& DestValueModule)
{
	DestValueModule.Weight = this->Weight;
	DestValueModule.Bias = this->Bias;
}

void PolicyGradientRL::PH_PGDNN::SoftCopyReceive(const PH_PGDNN& Source, float Alpha)
{
	this->Weight = CoreAccess->MatrixAddMatrix(CoreAccess->MatrixMultiplyWithNumber(Source.Weight, Alpha), CoreAccess->MatrixMultiplyWithNumber(this->Weight, (1.0f - Alpha)));
	this->Bias = ((Source.Bias*Alpha)+(this->Bias*(1.0f - Alpha)));
}

PHVector PolicyGradientRL::PH_PGDNN::CalculateLossRespectToInput()
{
	return PH_FFN_Layer::CalculateLossRespectToInput();
}

void PolicyGradientRL::PH_PGDNN::ClippingWeightData(float LowestClip, float HighestClip)
{
	//CLIPPING FOR WEIGHT
	for (int r = 0; r < InputNodes; r++)
	{
		for (int c = 0; c < OutputNodes; c++)
		{
			//Clipping
			if (Weight.GetElementOnIndex(r, c) < LowestClip)
			{
				Weight.SetElementOnIndex(r, c, LowestClip);
			} elif(Weight.GetElementOnIndex(r, c) > HighestClip)
			{
				Weight.SetElementOnIndex(r, c, HighestClip);
			}
		}
	}
}

void PolicyGradientRL::PH_PGDNN::ClippingBiasData(float LowestClip, float HighestClip)
{
	//CLIPPING FOR BIAS
	for (int d = 0; d < OutputNodes; d++)
	{
		//Clipping
		if (Bias[d] < LowestClip)
		{
			Bias[d] = LowestClip;
		} elif(Bias[d] > HighestClip)
		{
			Bias[d] = HighestClip;
		}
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
 *
 *
 *
 *
 *
 *
 */




std::string PH_Cate_AdvancedSAC::AgentNames="";
std::string PH_Cate_AdvancedSAC::PathExperienceFiles = "";

std::tuple<PHMatrix2D,PHMatrix2D> PH_Cate_AdvancedSAC::SearchMinimum_Q_Value(std::tuple<PHMatrix2D, PHMatrix2D, PHMatrix2D> FirstTuple,std::tuple<PHMatrix2D, PHMatrix2D, PHMatrix2D> SecondTuple)
{
	//With 3 critic network can create 6 possibility combination
	PHMatrix2D Combination1 = CoreAccess->MatrixSubtractMatrix(std::get<0>(FirstTuple), std::get<1>(SecondTuple));
	PHMatrix2D Combination2 = CoreAccess->MatrixSubtractMatrix(std::get<0>(FirstTuple), std::get<2>(SecondTuple));
	PHMatrix2D Combination3 = CoreAccess->MatrixSubtractMatrix(std::get<1>(FirstTuple), std::get<0>(SecondTuple));
	PHMatrix2D Combination4 = CoreAccess->MatrixSubtractMatrix(std::get<1>(FirstTuple), std::get<2>(SecondTuple));
	PHMatrix2D Combination5 = CoreAccess->MatrixSubtractMatrix(std::get<2>(FirstTuple), std::get<0>(SecondTuple));
	PHMatrix2D Combination6 = CoreAccess->MatrixSubtractMatrix(std::get<2>(FirstTuple), std::get<1>(SecondTuple));

	std::tuple<PHMatrix2D,PHMatrix2D> Result= std::make_tuple(std::get<0>(FirstTuple),std::get<1>(SecondTuple));
	if(Combination2.TotalSumOfAllElement()< CoreAccess->MatrixMultiplyMatrix(std::get<0>(Result),std::get<1>(Result)).TotalSumOfAllElement())
	{
		Result = std::make_tuple(std::get<0>(FirstTuple), std::get<2>(SecondTuple));
	} elif (Combination3.TotalSumOfAllElement()< CoreAccess->MatrixMultiplyMatrix(std::get<0>(Result), std::get<1>(Result)).TotalSumOfAllElement())
	{
		Result = std::make_tuple(std::get<1>(FirstTuple), std::get<0>(SecondTuple));
	} elif (Combination4.TotalSumOfAllElement()< CoreAccess->MatrixMultiplyMatrix(std::get<0>(Result), std::get<1>(Result)).TotalSumOfAllElement())
	{
		Result = std::make_tuple(std::get<1>(FirstTuple), std::get<2>(SecondTuple));
	} elif (Combination5.TotalSumOfAllElement()< CoreAccess->MatrixMultiplyMatrix(std::get<0>(Result), std::get<1>(Result)).TotalSumOfAllElement())
	{
		Result = std::make_tuple(std::get<2>(FirstTuple), std::get<0>(SecondTuple));
	} elif(Combination6.TotalSumOfAllElement()< CoreAccess->MatrixMultiplyMatrix(std::get<0>(Result), std::get<1>(Result)).TotalSumOfAllElement())
	{
		Result = std::make_tuple(std::get<2>(FirstTuple), std::get<1>(SecondTuple));
	}
	return Result;
}

bool PH_Cate_AdvancedSAC::CheckAvailableMemory(const std::string& PathOfFile, const std::string &AgentNameCheck) const
{
	if (std::filesystem::exists(PathOfFile))
	{
		std::string fill;
		std::fstream stream(PathOfFile);
		copy(std::istream_iterator<char>{ stream >> std::noskipws }, {}, back_inserter(fill));
		if (Contains(fill, (AgentNameCheck)))
		{
			return true;
		}
	}
	return false;
}


PH_Cate_AdvancedSAC::PH_Cate_AdvancedSAC(int NumDenseActor,int NumDenseCritic,int BatchSize)
{
	LastReward = 0;
	Decay = 0.98f;
	ActorModule.resize(NumDenseActor);
	DenseActorNet = NumDenseActor;
	MainCriticNet = PH_Critic3Pairing(NumDenseCritic);
	TargetCriticNet = PH_Critic3Pairing(NumDenseCritic);
	LastAdaptiveLearningRate = ALPHA_LEARNING_RATE;
	this->BatchSizeData = BatchSize;
}

void PH_Cate_AdvancedSAC::Init(int FeatureInputSizeNode, int OutputSizeNode,int StepForUpdate, float DecayNum, int IterationCopyWeight, int BackupIterationNum, const std::string& PathParameterMem,const std::string& PathExperienceMem, const std::string &NameOfAgent)
{
	this->InputStates.resize(FeatureInputSizeNode);
	this->Decay = DecayNum;
	this->IterationCopyWeightEvery = IterationCopyWeight;
	this->BackupIteration = BackupIterationNum;
	this->LastAdaptiveLearningRate = ALPHA_LEARNING_RATE;
	this->PathExperienceFiles = PathExperienceMem;
	EntropyTemperatureAlpha = 0.2f;

	//INISIALISASI JARINGAN CRITIC UTAMA DAN TARGET DISUSUL DENGAN COPY PARAMETER JARINGAN CRITIC UTAMA KE TARGET
	MainCriticNet.Init((FeatureInputSizeNode + OutputSizeNode), OutputSizeNode,BatchSizeData,StepForUpdate,PathParameterMem, NameOfAgent, "MainCritic");
	TargetCriticNet.Init((FeatureInputSizeNode + OutputSizeNode), OutputSizeNode,BatchSizeData,StepForUpdate,PathParameterMem,NameOfAgent, "TargetCritic");
	TargetCriticNet.ReceiveTunableParameter(MainCriticNet);

	if(CheckAvailableMemory(PathParameterMem,NameOfAgent))
	{
		//DOWNLOAD
		ActorModule[0].InitialIdentity(AF_SiLU,GradDescent,LF_MSE,PathParameterMem, NameOfAgent, "ActorPolicy", "AM", 0);
		ActorModule[0].Init_DownloadParameterData(FeatureInputSizeNode, OutputSizeNode,BatchSizeData,StepForUpdate);
		for (int i = 1; i < -1; i++)
		{
			ActorModule[i].InitialIdentity(AF_SiLU,GradDescent,LF_MSE,PathParameterMem, NameOfAgent, "ActorPolicy", "AM", i);
			ActorModule[i].Init_DownloadParameterData(OutputSizeNode, OutputSizeNode,BatchSizeData,StepForUpdate);
		}
		ActorModule[DenseActorNet - 1].InitialIdentity(AF_GumbelSoftmax, GradDescent, LF_CategoryEntropy, PathParameterMem, NameOfAgent, "ActorPolicy", "AM", DenseActorNet - 1);
		ActorModule[DenseActorNet - 1].Init_DownloadParameterData(OutputSizeNode, OutputSizeNode,BatchSizeData,StepForUpdate);
	} else
	{
		//DISTRIBUTION
		ActorModule[0].InitialIdentity(AF_SiLU,GradDescent,LF_MSE,PathParameterMem, NameOfAgent, "ActorPolicy", "AM", 0);
		ActorModule[0].Init_DataDistribution(FeatureInputSizeNode, OutputSizeNode,BatchSizeData,StepForUpdate);
		for(int i=1;i<(DenseActorNet-1);i++)
		{
			ActorModule[i].InitialIdentity(AF_SiLU,GradDescent,LF_MSE,PathParameterMem, NameOfAgent, "ActorPolicy", "AM", i);
			ActorModule[i].Init_DataDistribution(OutputSizeNode, OutputSizeNode,BatchSizeData,StepForUpdate);
		}
		ActorModule[DenseActorNet - 1].InitialIdentity(AF_GumbelSoftmax, GradDescent, LF_CategoryEntropy, PathParameterMem, NameOfAgent, "ActorPolicy", "AM", DenseActorNet - 1);
		ActorModule[DenseActorNet - 1].Init_DataDistribution(OutputSizeNode, OutputSizeNode,BatchSizeData,StepForUpdate);
	}

	//CHECK REPLAY BUFFER MEMORY IS AVAILABLE?
	if(CheckAvailableMemory(PathExperienceMem,NameOfAgent))
	{
		MemoryReplayBuffer.LoadExperienceMemoryFromFile(PathExperienceMem, NameOfAgent);
	}
}

void PH_Cate_AdvancedSAC::SetBackupIterationParameter(int BackupIterationNum)
{
	this->BackupIteration = BackupIterationNum;
}

void PH_Cate_AdvancedSAC::SetPolyakIterationCopy(int IterationCopyEvery)
{
	this->IterationCopyWeightEvery = IterationCopyEvery;
}

int PH_Cate_AdvancedSAC::Predict(const PHVector& NewState)
{
	//Test input size of new state
	if (InputStates.GetSize() == NewState.GetSize())
	{
		if (InputStates.Compare(NewState) == false) {
			InputStates = NewState;
		}
	}
	else
	{
		wchar_t buf[180];
		_snwprintf_s(buf, 179, L"Size input and setup not match,the size New data is (%i) and Setup is (%i)", NewState.GetSize(), InputStates.GetSize());
		MessageBox(NULL, buf, TEXT("Advanced A2C module"), MB_OK);
	}


	//Take action from Action Network
	ActorModule[0].InputDataLayer(InputStates);
	for (int i = 1; i < DenseActorNet; i++)
	{
		ActorModule[i].InputDataLayer(ActorModule[i - 1].ForwardPass());
	}

	//Copying result to another matrix 
	ResultForwardPassAction = ActorModule[DenseActorNet - 1].ForwardPass();

	//Store value together with input state to Critic module
	MainCriticNet.InputDataToModule(CoreAccess->CombineVector(InputStates, ResultForwardPassAction));

	//Calculate Q value based on current action
	ResultQ_Value = std::get<1>(MainCriticNet.GetMinimumQ_Function(ResultForwardPassAction.ArgMax()));

	//INCREASE ITERATION NUMBER
	TotalIteration += 1;

	return ResultForwardPassAction.ArgMax();
}

float PH_Cate_AdvancedSAC::GetLossActorPolicy() const
{
	return ActorModule[DenseActorNet - 1].GetTotalLossError();
}

float PH_Cate_AdvancedSAC::GetMeanLossCritic() const
{
	return (MainCriticNet.GetLossFirstCritic() + MainCriticNet.GetLossSecondCritic() + MainCriticNet.GetLossThirdCritic()) / 3.0;
}

int PH_Cate_AdvancedSAC::GetTotalNumberParameters() const
{
	int TotalNumber = 0;
	for(int i=0;i<DenseActorNet;i++)
	{
		TotalNumber += ActorModule[i].GetTotalNumberParameters();
	}
	TotalNumber += MainCriticNet.GetTotalNumberParameters();
	TotalNumber += TargetCriticNet.GetTotalNumberParameters();
	return TotalNumber;
}

void PH_Cate_AdvancedSAC::ForwardPass(const PHVector& NewState)
{
	//Test input size of new state
	if (InputStates.GetSize() == NewState.GetSize())
	{
		if (InputStates.Compare(NewState) == false) {
			InputStates = NewState;
		}
	}
	else
	{
		wchar_t buf[180];
		_snwprintf_s(buf, 179, L"Size input and setup not match,the size New data is (%i) and Setup is (%i)", NewState.GetSize(), InputStates.GetSize());
		MessageBox(NULL, buf, TEXT("Advanced A2C module"), MB_OK);
	}


	//Take action from Action Network
	ActorModule[0].InputDataLayer(InputStates);
	for(int i=1;i<DenseActorNet;i++)
	{
		ActorModule[i].InputDataLayer(ActorModule[i - 1].ForwardPass());
	}

	//Copying result to another matrix 
	ResultForwardPassAction = ActorModule[DenseActorNet - 1].ForwardPass();
	
	//Store value together with input state to Critic module
	MainCriticNet.InputDataToModule(CoreAccess->CombineVector(InputStates,ResultForwardPassAction));

	//Calculate Q value based on current action
	ResultQ_Value = std::get<1>(MainCriticNet.GetMinimumQ_Function(ResultForwardPassAction.ArgMax()));
}


void PH_Cate_AdvancedSAC::BackwardPass(const PHVector& NextState, float Consequence)
{
	//TAHAP INI MERUPAKAN PERSIAPAN SEBELUM BACKPROP
	this->CurrentProcess = BackwardPropagation;
	LastAdaptiveLearningRate = ((LastAdaptiveLearningRate*sqrtf(1.0-BETA2_LEARNING_RATE))/(1.0f-BETA1_LEARNING_RATE))+CorePH::ClampNumber((0.1f - 0.1f*ActModule->SigmoidActivationFunction(Consequence - (AccumulatedConsequence / static_cast<float>(TotalIteration)))), 0.001f, 0.01f);
	AccumulatedConsequence += Consequence;

	//NEXT STATE AKAN DIMASUKKAN KE JARINGAN ACTOR POLICY UNTUK SIMULASI TINDAKAN YANG BARU
	ActorModule[0].InputDataLayer(NextState);
	for(int i=1;i<DenseActorNet;i++)
	{
		ActorModule[i].InputDataLayer(ActorModule[i - 1].ForwardPass());
	}
	
	const PHVector ResultTempAction = ActorModule[DenseActorNet - 1].ForwardPass();
	
	//TINDAKAN BARU AKAN DIGABUNG DENGAN NEXT STATE LALU DIINPUT KE JARINGAN TARGET CRITIC/TARGET Q
	TargetCriticNet.InputDataToModule(CoreAccess->CombineVector(ResultTempAction,NextState));

	//JARINGAN TARGET CRITIC AKAN MENGHASILKAN BEBERAPA NILAI Q, AKAN DIPILIH NILAI Q TERKECIL
	ResultQ_Target = std::get<1>(TargetCriticNet.GetMinimumQ_Function(ResultTempAction.ArgMax()));


	//PERHITUNGAN TEMPORAL DIFFERENCE ERROR MENGGUNAKAN TAMBAHAN ENTROPY. ENTROPY DIDASARKAN PADA TINDAKAN YANG DIAMBIL
	const float TemporalDifferenceError = (Consequence + (Decay * ResultQ_Target)-(CoreAccess->In(ResultTempAction[ResultTempAction.ArgMax()])*EntropyTemperatureAlpha) - ResultQ_Value);

	//MEMULAI UPDATE UNTUK JARINGAN CRITIC UTAMA
	MainCriticNet.BackwardPass(TemporalDifferenceError, LastAdaptiveLearningRate,Consequence);

	//MEMULAI SOFT COPY DARI JARINGAN CRITIC UTAMA KE JARINGAN CRITIC TARGET
	TargetCriticNet.SoftCopyReceive(MainCriticNet, 1.0f / static_cast<float>(IterationCopyWeightEvery));

	//HASIL SIMULASI TINDAKAN TERAKHIR DIGABUNGKAN KEMBALI DENGAN NEXT STATE UNTUK DIBAWA MASUK KE JARINGAN CRITIC UTAMA
	MainCriticNet.InputDataToModule(CoreAccess->CombineVector(ResultForwardPassAction,NextState));
	
	
	const float CalcTarget = CoreAccess->CalculateDotVector(ResultForwardPassAction,(CoreAccess->InVector(ResultForwardPassAction)*EntropyTemperatureAlpha)- std::get<1>(MainCriticNet.GetMinimumQ_Function(ResultForwardPassAction.ArgMax())));
	PHVector Target(ResultForwardPassAction.size());
	Target.SetAllDataWith(CalcTarget);
	//UPDATE ACTOR NETWORK
	ActorModule[DenseActorNet - 1].GradientLoss(Target, LastAdaptiveLearningRate,true);
	if (ActorModule[DenseActorNet - 1].IsTimeForUpdateParameter()) {
		for (int i = (DenseActorNet - 2); i >= 0; i--)
		{
			ActorModule[i].GradientLoss(ActorModule[i + 1].CalculateLossRespectToInput(), LastAdaptiveLearningRate, false);
		}

		//Clipping Policy Actor Network
		for (int i = 0; i < DenseActorNet; i++)
		{
			ActorModule[i].ClippingBiasData(-BiasClipping, BiasClipping);
			ActorModule[i].ClippingWeightData(-WeightClipping, WeightClipping);
		}
	}

	//UPDATE ENTROPY TEMPERATURE
	const float DeltaEntropyTemperature = -1.0f * CoreAccess->CalculateDotVector(ResultForwardPassAction, CoreAccess->InVector(ResultForwardPassAction));
	EntropyTemperatureAlpha = EntropyTemperatureAlpha - DeltaEntropyTemperature;
}


/*
 *
 *
 *
 *
 */

void PH_Cate_AdvancedSAC::Learn(const PHVector& NextState, float Consequence)
{
	//TAHAP MENYIMPAN EXPERIENCE KE MEMORY

	//MemoryReplayBuffer.SubmitMemoryExperience(InputStates, ResultForwardPassAction.ArgMax(), Consequence, NextState);
	


	//MENGECEK APAKAH REPLAY MEMORY SUDAH TERISI
	if (MemoryReplayBuffer.TotalUsedExperienceMemory() > (BatchSizeData+2)) {
		//MELAKUKAN TRAINING SEBANYAK BACTH SIZE DATA YAITU FORWARD DAN BACKWARD SEBANYAK BATCH SIZE
		const std::vector<MemorySystem::PHExperienceMemory> ReplayBatches = MemoryReplayBuffer.GetRandomBatchReplayExperience(BatchSizeData,true);
		for (MemorySystem::PHExperienceMemory GetExpMem : ReplayBatches)
		{
			ForwardPass(GetExpMem.InputState);
			BackwardPass(GetExpMem.NextState, GetExpMem.Consequence);
		}
	} else
	{
		BackwardPass(NextState, Consequence);
	}


	/*BACKUP PARAMETER PROCESS*/
	if (TotalIteration % BackupIteration == 0) {
		std::cout << std::endl << "Don't Turn off network when this process running ";
		//Set type process
		this->CurrentProcess = BackupParameter;

		const auto start = std::chrono::steady_clock::now();
		//Storing data parameter for target network
		MainCriticNet.StoreAndWriteParameterMemory();

		TargetCriticNet.StoreAndWriteParameterMemory();

		for (int i = 0; i < DenseActorNet; i++)
		{
			ActorModule[i].StoreAndWriteParameterMemory();
		}
		//Set type process
		this->CurrentProcess = BackupExperienceReplay;

		MemoryReplayBuffer.SaveExperienceMemoryToFile(PathExperienceFiles, AgentNames);
		BackupParameterDataTime = std::chrono::steady_clock::now() - start;
		std::cout << std::endl << BackupParameterDataTime.count();
	}
}

void PH_Cate_AdvancedSAC::SetPathParameterBackupFiles(const std::string& PathBackup)
{
	MainCriticNet.SetPathParameterBackupFiles(PathBackup);
	TargetCriticNet.SetPathParameterBackupFiles(PathBackup);

	for(int i=0;i<DenseActorNet;i++)
	{
		ActorModule[i].SetPathParameterBackupFiles(PathBackup);
	}
}

void PH_Cate_AdvancedSAC::SetPathExperienceReplayFiles(const std::string& PathBackup)
{
	this->PathExperienceFiles = PathBackup;
}

void PH_Cate_AdvancedSAC::ReceiveTunableParameter(const PH_Cate_AdvancedSAC& SourceNetwork)
{
	MainCriticNet.ReceiveTunableParameter(SourceNetwork.MainCriticNet);
	TargetCriticNet.ReceiveTunableParameter(SourceNetwork.TargetCriticNet);

	for(int i=0;i<DenseActorNet;i++)
	{
		ActorModule[i].ReceiveTunableParameter(SourceNetwork.ActorModule[i]);
	}
}

void PH_Cate_AdvancedSAC::TransferTunableParameter(PH_Cate_AdvancedSAC& DestinationNetwork)
{
	MainCriticNet.TransferTunableParameter(DestinationNetwork.MainCriticNet);
	TargetCriticNet.TransferTunableParameter(DestinationNetwork.TargetCriticNet);

	for(int i=0;i<DenseActorNet;i++)
	{
		ActorModule[i].TransferTunableParameter(DestinationNetwork.ActorModule[i]);
	}
}

void PH_Cate_AdvancedSAC::SoftCopyReceive(const PH_Cate_AdvancedSAC& Source, float Alpha)
{
	MainCriticNet.SoftCopyReceive(Source.MainCriticNet,Alpha);
	TargetCriticNet.SoftCopyReceive(Source.TargetCriticNet, Alpha);

	for (int i = 0; i < DenseActorNet; i++)
	{
		ActorModule[i].SoftCopyReceive(Source.ActorModule[i],Alpha);
	}
}

void PH_Cate_AdvancedSAC::StoreAndWriteParameterMemory()
{
	MainCriticNet.StoreAndWriteParameterMemory();
	TargetCriticNet.StoreAndWriteParameterMemory();

	for(int i=0;i<DenseActorNet;i++)
	{
		ActorModule[i].StoreAndWriteParameterMemory();
	}
}

void PH_Cate_AdvancedSAC::LoadBackupDataMemory()
{
	MainCriticNet.LoadBackupParameterDataMemory();
	TargetCriticNet.LoadBackupParameterDataMemory();
	for(int i=0;i<DenseActorNet;i++)
	{
		ActorModule[i].LoadBackupParameterData();
	}
	MemoryReplayBuffer.LoadExperienceMemoryFromFile(PathExperienceFiles, AgentNames);
}

void PH_Cate_AdvancedSAC::ResetReinforcementLearningParameter()
{
	this->LastReward = 0;
	this->TotalIteration = 0;
}

void PH_Cate_AdvancedSAC::SetClippingParameter(float WeightClip, float BiasClip)
{
	this->WeightClipping = WeightClip;
	this->BiasClipping = BiasClip;
}

void PH_Cate_AdvancedSAC::SetAsStochastic(bool bIsStochastic, int ForHowManyIteration)
{
	if(bIsStochastic)
	{
		if(ForHowManyIteration==0)
		{
			ActorModule[DenseActorNet - 1].SetTypeActivationFunction(AF_GumbelSoftmax);
		} else
		{
			if(TotalIteration>ForHowManyIteration)
			{
				ActorModule[DenseActorNet - 1].SetTypeActivationFunction(AF_Softmax);
			} else
			{
				ActorModule[DenseActorNet - 1].SetTypeActivationFunction(AF_GumbelSoftmax);
			}
		}
	} else
	{
		ActorModule[DenseActorNet - 1].SetTypeActivationFunction(AF_Softmax);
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
 *
 *
 *
 */

#endif
