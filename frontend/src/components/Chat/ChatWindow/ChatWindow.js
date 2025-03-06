import React, { useEffect, useState, useRef } from "react";
import { List, Input, Button, message, Typography, Spin } from "antd";
import chatApi from "../../../services/chatService";
import "./ChatWindow.css";
import MarkdownViewer from "../../../shared/components/markdown/MarkdownViewer";

const { Text, Paragraph } = Typography;

function ChatWindow({ chatId }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);

  useEffect(() => {
    fetchMessages();
  }, [chatId]);

  const fetchMessages = async () => {
    try {
      const chat = (await chatApi.fetchChats()).data.response.find(
        (s) => s.chat_id === chatId
      );
      setMessages(chat ? chat.messages || [] : []);
    } catch (e) {
      message.error("Failed to fetch messages: " + e.message);
    }
  };

  const sendMessage = async () => {
    if (!input.trim()) return;
    try {
      const userMessage = {
        role: "user",
        content: input,
        timestamp: new Date(),
      };
      setMessages([...messages, userMessage]);
      setInput("");
      setIsLoading(true);

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: "Bot is thinking",
          timestamp: new Date(),
        },
      ]);

      const response = await fetch(
        `${process.env.REACT_APP_API_BASE_URL}/chat/chats/${chatId}/messages`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ role: "user", content: input }),
        }
      );

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      const data = await response.json();
      const botResponse = data.answer;

      setMessages((prev) =>
        prev
          .filter((msg) => msg.content !== "Bot is thinking")
          .concat({
            role: "assistant",
            content: botResponse,
            timestamp: new Date(),
          })
      );
      setIsLoading(false);
    } catch (e) {
      message.error("Failed to send message: " + e.message);
      setIsLoading(false);
      setMessages((prev) =>
        prev.filter((msg) => msg.content !== "Bot is thinking")
      );
    }
  };

  const clearHistory = async () => {
    try {
      await chatApi.clearHistory(chatId);
      setMessages([]);
      message.success("Chat history cleared.");
    } catch (e) {
      message.error("Failed to clear history: " + e.message);
    }
  };

  const handleKeyPress = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  return (
    <div className="chat-window">
      <List
        className="chat-messages"
        dataSource={messages}
        renderItem={(msg) => (
          <List.Item
            className={
              msg.role === "user" ? "user-message" : "assistant-message"
            }
          >
            {/* <Text strong className="message-label">{msg.role === 'user' ? 'You' : 'Bot'}:</Text> */}
            <div
              className={msg.role === "assistant" ? "bot-text" : "user-text"}
            >
              {msg.content === "Bot is thinking" ? (
                <Spin size="small" />
              ) : (
                <MarkdownViewer markdownContent={msg.content} />
              )}
            </div>
            {msg.timestamp &&
              msg.content !== "Bot is thinking" &&
              (console.log("Debug: Timestamp:", msg.timestamp),
              (
                <div className="timestamp">
                  <small>{new Date(msg.timestamp).toLocaleTimeString()}</small>
                </div>
              ))}
          </List.Item>
        )}
      />
      <div className="chat-input">
        <Input.TextArea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyPress={handleKeyPress}
          rows={3}
          placeholder="Type your message..."
          size="large"
          className="chat-input-area"
          disabled={isLoading}
        />
        <div className="chat-actions">
          <Button
            type="primary"
            onClick={sendMessage}
            size="middle"
            className="send-button"
            disabled={isLoading}
          >
            Send
          </Button>
          <Button
            onClick={clearHistory}
            size="middle"
            danger
            className="clear-button"
            disabled={isLoading}
          >
            Clear History
          </Button>
        </div>
      </div>
    </div>
  );
}

export default ChatWindow;
