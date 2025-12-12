import time
import hydra
import wandb
from omegaconf import DictConfig, OmegaConf
import subprocess
import os
import urllib.parse
import json5

# 导入 Qwen-Agent 核心组件
# 假设您已将 Qwen-Agent 框架安装到您的环境中
from qwen_agent.agents import Assistant 
from qwen_agent.tools.base import BaseTool, register_tool
from qwen_agent.utils.output_beautify import typewriter_print

# --- 辅助函数：获取 Git Commit Hash (用于唯一标识实验) ---
def get_git_hash():
    """获取当前 Git Commit Hash，如果失败则返回 unknown。"""
    try:
        # 确保我们在 Git 仓库中
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD']).strip().decode('ascii')
    except:
        return 'unknown'

# --- 辅助函数：模拟自定义工具 MyImageGen 的定义 ---
@register_tool('my_image_gen')
class MyImageGen(BaseTool):
    # `description` 用于告诉智能体该工具的功能。
    description = 'AI 绘画（图像生成）服务，输入文本描述，返回基于文本信息绘制的图像 URL。'
    # `parameters` 告诉智能体该工具有哪些输入参数。
    parameters = [{
        'name': 'prompt',
        'type': 'string',
        'description': '期望的图像内容的详细描述',
        'required': True
    }]

    def call(self, params: str, **kwargs) -> str:
        # `params` 是由 LLM 智能体生成的参数。
        prompt = json5.loads(params)['prompt']
        prompt = urllib.parse.quote(prompt)
        return json5.dumps(
            {'image_url': f'https://image.pollinations.ai/prompt/{prompt}'},
            ensure_ascii=False)

# --- 实验核心逻辑：用 Hydra 参数驱动 Agent ---
def run_agent_evaluation(cfg):
    
    # 1. 提取配置参数
    llm_cfg = {
        'model': cfg.experiment.model_id,
        'model_type': cfg.llm.model_type,
        'generate_cfg': {
            'top_p': cfg.llm.generate_cfg.top_p,
            'temperature': cfg.llm.generate_cfg.temperature
        }
    }
    
    # 打印运行信息
    print("--------------------------------------------------")
    print(f"🚀 运行实验: {cfg.experiment.name}")
    print(f"🔥 Temperature: {cfg.llm.generate_cfg.temperature}")
    print(f"💬 Prompt: {cfg.agent.system_instruction[:30]}...")
    print(f"📊 Test Query: {cfg.data.test_query}")
    print("--------------------------------------------------")
    
    # 2. 创建智能体 (Bot) - 使用配置参数
    bot = Assistant(
        llm=llm_cfg,
        system_message=cfg.agent.system_instruction,
        function_list=cfg.agent.function_list,
        files=cfg.data.files
    )

    # 3. 执行单次评估任务
    query = cfg.data.test_query 
    messages = [{'role': 'user', 'content': query}]
    
    # 追踪工具调用次数和最终结果
    tool_calls = 0  
    final_response = ''

    # 运行 Agent 并统计结果
    start_time = time.time()
    for response_segment in bot.run(messages=messages):
        # 实际评估时，这里可以加入更详细的日志或断言
        if 'tool_calls' in response_segment:
            tool_calls += len(response_segment['tool_calls'])
        if 'content' in response_segment:
            final_response += response_segment['content']
            
    end_time = time.time()
    
    # --- 评估指标 ---
    latency = end_time - start_time
    
    # 假设的准确性指标
    # success: 判断 Agent 是否成功使用了 'my_image_gen' 和 'code_interpreter'
    success = (tool_calls >= 2) 
    score = 1.0 if success else 0.0

    return score, latency, tool_calls

# --- Hydra 入口和 WandB 初始化 ---
@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig):
    
    # 1. 附加运行时的元数据
    cfg.run_details = OmegaConf.create({
        "git_hash": get_git_hash(),
        "branch": subprocess.check_output(['git', 'rev-parse', '--abbrev-ref', 'HEAD']).strip().decode('ascii')
    })
    
    # 2. 初始化 WandB
    # *************************************************************************
    # 提示: 如果这是您第一次运行 WandB, 它可能会要求您登录。
    # 您需要在终端执行 'wandb login' 并粘贴您的 API Key。
    # *************************************************************************
    wandb.init(
        project="Qwen-Agent-Optimization",
        config=OmegaConf.to_container(cfg, resolve=True),
        name=f"{cfg.experiment.name}-{cfg.run_details.git_hash}",
        tags=[cfg.experiment.model_id, cfg.run_details.branch]
    )
    
    # 3. 运行实验
    evaluation_score, avg_latency, tool_calls = run_agent_evaluation(cfg)

    # 4. 记录核心指标
    wandb.log({
        "evaluation/score": evaluation_score,
        "performance/latency_sec": avg_latency,
        "agent/tool_calls": tool_calls
    })
    
    wandb.finish()
    print(f"✅ 实验完成! 评估得分: {evaluation_score:.4f}")

if __name__ == "__main__":
    main()