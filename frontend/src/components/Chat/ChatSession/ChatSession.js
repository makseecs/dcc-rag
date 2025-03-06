import React, { useEffect, useState } from "react";
import { List, Button, Input, message } from "antd";
import chatApi from "../../../services/chatService";
import { useAuth } from "../../../contexts/AuthContext/AuthContext";

function Chats({ selectedChat, setSelectedChat }) {
  const [chats, setChats] = useState([]);
  const [chatHistory, setChatHistory] = useState([]);
  const [newChatName, setnewChatName] = useState("");
  const { user } = useAuth();

  useEffect(() => {
    fetchChats();
  }, []);

  const fetchChats = async () => {
    const response = await chatApi.fetchChats(user.token);
    setChats(response.data);
  };

  const createChat = async () => {
    if (!newChatName.trim()) return message.error("Chat name cannot be empty.");
    try {
      const response = await chatApi.createChat(user.token, {
        title: newChatName,
      });
      setChats([...chats, response.data]);
      setSelectedChat(response.data.chat_id);
      setnewChatName("");
    } catch (e) {
      message.error("Failed to create chat: " + e.message);
    }
  };
  const deleteChat = async (chatId) => {
    try {
      await chatApi.deleteChat(user.token, chatId);
      setChats(chats.filter((s) => s.chat_id !== chatId));
      if (selectedChat === chatId) setSelectedChat(null);
      message.success("Chat deleted.");
    } catch (e) {
      message.error("Failed to delete chat: " + e.message);
    }
  };
  const fetchChatHistory = async (chatId) => {
    const response = await chatApi.fetchChatHistory(user.token, chatId);
    setChatHistory(response.data.messages || []);
  }
  const handleChatClick = (chat) => {
    setSelectedChat(chat.chat_id);
    fetchChatHistory(chat.chat_id);
  };
  return (
    <div className="chat-chat">
      <Input
        placeholder="New Chat Name"
        value={newChatName}
        onChange={(e) => setnewChatName(e.target.value)}
        size="large"
      />
      <Button
        type="primary"
        onClick={createChat}
        size="large"
        style={{ marginTop: 8, width: "100%" }}
      >
        Create Chat
      </Button>
      <List
        dataSource={chats}
        renderItem={(chat) => (
          <List.Item
            actions={[
              <Button
                danger
                size="small"
                onClick={() => deleteChat(chat.chat_id)}
              >
                Delete
              </Button>,
            ]}
            onClick={() => handleChatClick(chat.chat_id)}
            className={selectedChat === chat.chat_id ? "selected" : ""}
          >
            <div>
              <strong>{chat.name}</strong>
              <br />
              <small>{new Date(chat.last_updated).toLocaleString()}</small>
            </div>
          </List.Item>
        )}
      />
    </div>
  );
}

export default Chats;
