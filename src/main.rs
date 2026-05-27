use async_openai::{Client, config::OpenAIConfig};
use clap::Parser;
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    env, fs,
    io::Write,
    process,
    process::{Command, Output},
    str::FromStr,
};

#[derive(Parser)]
#[command(author, version, about)]
struct Args {
    #[arg(short = 'p', long)]
    prompt: String,
}

#[derive(serde::Serialize)]
struct Message {
    role: String,

    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Value>,
}

enum Tool {
    Read,
    Write,
    Bash,
}

impl FromStr for Tool {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "Read" => Ok(Tool::Read),
            "Write" => Ok(Tool::Write),
            "Bash" => Ok(Tool::Bash),
            _ => Err(()),
        }
    }
}

fn execute_tool(tool: Tool, args: Value) -> Message {
    match tool {
        Tool::Read => {
            let file_path = args["file_path"].as_str().unwrap_or("");
            let message = Message {
                role: "tool".to_string(),
                content: Some(read(file_path)),
                tool_call_id: None,
                tool_calls: None,
            };
            return message;
        }
        Tool::Write => {
            let file_path = args["file_path"].as_str().unwrap_or("");
            let content = args["content"].as_str().unwrap_or("");
            write(file_path, content);
            return Message {
                role: "tool".to_string(),
                content: Some(content.to_string()),
                tool_call_id: None,
                tool_calls: None,
            };
        }
        Tool::Bash => {
            let command = args["command"].as_str().unwrap_or("");
            let result = bash(command);
            return Message {
                role: "tool".to_string(),
                content: Some(result),
                tool_call_id: None,
                tool_calls: None,
            };
        }
    }
}

fn bash(command: &str) -> String {
    let output = Command::new("sh").args(["-c", command]).output();
    match output {
        Ok(op) => {
            if op.status.success() {
                String::from_utf8_lossy(&op.stdout).to_string()
            } else {
                String::from_utf8_lossy(&op.stderr).to_string()
            }
        }
        Err(err) => format!("Failed to execute command: {err}").to_string(),
    }
}

fn write(file_path: &str, content: &str) {
    let mut file = fs::File::create(file_path).expect("Failed to create file");
    file.write_all(content.as_bytes())
        .expect("Failed to write file");
}

fn read(file_path: &str) -> String {
    fs::read_to_string(file_path).unwrap_or("".to_string())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    let base_url = env::var("OPENROUTER_BASE_URL")
        .unwrap_or_else(|_| "https://openrouter.ai/api/v1".to_string());

    let api_key = env::var("OPENROUTER_API_KEY").unwrap_or_else(|_| {
        eprintln!("OPENROUTER_API_KEY is not set");
        process::exit(1);
    });

    let config = OpenAIConfig::new()
        .with_api_base(base_url)
        .with_api_key(api_key);

    let client = Client::with_config(config);

    #[allow(unused_variables)]
    let mut messages: Vec<Message> = Vec::new();
    messages.push(Message {
        role: "user".to_string(),
        tool_call_id: None,
        content: Some(args.prompt),
        tool_calls: None,
    });
    loop {
        let response: Value = client
            .chat()
            .create_byot(json!({
                "messages": &messages,
                "model": "anthropic/claude-haiku-4.5",
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "Read",
                            "description": "Read and return the contents of a file",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "file_path": {
                                        "type": "string",
                                        "description": "The path to the file to read"
                                    }
                                },
                                "required": ["file_path"]
                            }
                        }
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "Write",
                            "description": "Write content to a file",
                            "parameters": {
                                "type": "object",
                                "required": ["file_path", "content"],
                                "properties": {
                                    "file_path": {
                                        "type": "string",
                                        "description": "The path to the file to write to"
                                    },
                                    "content": {
                                        "type": "string",
                                        "description": "The content to write to the file"
                                    }
                                },
                            }
                        }
                    },
                    {
                      "type": "function",
                      "function": {
                        "name": "Bash",
                        "description": "Execute a shell command",
                        "parameters": {
                          "type": "object",
                          "required": ["command"],
                          "properties": {
                            "command": {
                              "type": "string",
                              "description": "The command to execute"
                            }
                          }
                        }
                      }
                    }
                ]
            }))
            .await?;
        // You can use print statements as follows for debugging, they'll be visible when running tests.
        eprintln!("Logs from your program will appear here!");

        // TODO: Uncomment the lines below to pass the first stage
        messages.push(Message {
            role: "assistant".to_string(),
            content: response["choices"][0]["message"]["content"]
                .as_str()
                .map(|v| v.to_string()),
            tool_call_id: None,
            tool_calls: Some(response["choices"][0]["message"]["tool_calls"].clone()),
        });

        if let Some(tool_calls) = response["choices"][0]["message"]["tool_calls"].as_array() {
            for tool_call in tool_calls {
                if let Some(tool_name) = tool_call["function"]["name"].as_str() {
                    match tool_name.parse::<Tool>() {
                        Ok(tool) => {
                            let args_str =
                                tool_call["function"]["arguments"].as_str().unwrap_or("");
                            let id = tool_call["id"].as_str().unwrap_or("");
                            let args: Value = serde_json::from_str(args_str).unwrap();
                            let mut message = execute_tool(tool, args);
                            message.tool_call_id = Some(id.to_string());
                            messages.push(message);
                        }
                        Err(_) => {}
                    }
                }
            }
        } else {
            if let Some(content) = messages.last().and_then(|m| m.content.as_ref()) {
                println!("{}", content);
            }
            break;
        }
    }
    Ok(())
}
