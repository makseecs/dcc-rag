import React, { useState } from "react";
import {
  List,
  Popconfirm,
  Typography,
  Button,
  Modal,
  Slider,
  InputNumber,
  Tooltip,
  message,
  Input,
} from "antd";
import {
  DeleteOutlined,
  InfoCircleOutlined,
  SettingOutlined,
} from "@ant-design/icons";
import api from "../../../services/api";
import chatApi from "../../../services/chatService";
import { PlusOutlined } from "@ant-design/icons"; // Add this to imports

const { Text } = Typography;

const ChatSidebar = ({
  chats,
  selectedChat,
  onChatClick,
  onDeleteChat,
  fetchChats,
}) => {
  const [isModalVisible, setIsModalVisible] = useState(false);
  const [isNewChatModalVisible, setIsNewChatModalVisible] = useState(false); // New state for New Chat modal

  const [newChatName, setNewChatName] = useState(""); // State for new chat name
  const [settings, setSettings] = useState({
    TOP_N: 5,
    TEMPERATURE: 0.7,
    TOP_P: 0.9,
    TOP_K: 5,
    MAX_TOKENS: 8192,
    CHUNK_SIZE: 500,
    CHUNK_OVERLAP: 100,
  });

  // Handle slider changes
  const handleSliderChange = (key) => (value) => {
    setSettings((prevSettings) => ({
      ...prevSettings,
      [key]: value,
    }));
  };

  // Handle number input changes
  const handleNumberInputChange = (key) => (value) => {
    setSettings((prevSettings) => ({
      ...prevSettings,
      [key]: value,
    }));
  };

  // Open modal
  const showModal = () => {
    setIsModalVisible(true);
  };

  // Close modal
  const handleCancel = () => {
    setIsModalVisible(false);
  };
  const handleSaveSettings = async () => {
    try {
      const token = localStorage.getItem("token");
      const response = await api.saveSettings(token, settings);
      if (response.data.message === "Settings saved successfully") {
        message.success("Settings saved successfully!");
        setIsModalVisible(false); // Close the modal after saving
      }
    } catch (error) {
      console.error(
        "Failed to save settings:",
        error.response?.data || error.message
      );
      message.error("Failed to save settings.");
    }
  };
  // Open New Chat modal
  const showNewChatModal = () => {
    setIsNewChatModalVisible(true);
  };

  // Close New Chat modal
  const handleNewChatCancel = () => {
    setIsNewChatModalVisible(false);
    setNewChatName(""); // Reset the chat name input
  };

  // Create a new chat
  const handleCreateNewChat = async () => {
    try {
      const token = localStorage.getItem("token");
      const response = await chatApi.createChat(token, {
        title: newChatName || "New Chat",
      });
      const newChat = response.data;

      const chat = {
        chat_id: newChat.chat_id,
        title: newChatName,
        created_at: new Date().toISOString(),
      };
      // Update the chats list with the newly created chat
      chats.push(chat);

      fetchChats();
      onChatClick(chat);

      // Reset the modal and input field
      setIsNewChatModalVisible(false);
      setNewChatName("");

      message.success("New chat created successfully!");
    } catch (error) {
      console.error(
        "Failed to create new chat:",
        error.response?.data || error.message
      );
      message.error("Failed to create new chat.");
    }
  };
  return (
    <>
      <div
        style={{
          padding: "20px",
          fontWeight: "700",
          borderBottom: "1px solid #ddd",
          fontSize: "14px",
          paddingLeft: "25px",
        }}
      >
        Your Chats
      </div>
      <List
        dataSource={chats}
        style={{
          padding: "8px",
          maxHeight: "calc(100vh - 280px)",
          overflowY: "scroll",
        }}
        renderItem={(chat) => (
          <List.Item
            onMouseEnter={(e) => {
              const trashIcon = e.currentTarget.querySelector(".trash-icon");
              if (trashIcon) trashIcon.style.visibility = "visible";
            }}
            onMouseLeave={(e) => {
              const trashIcon = e.currentTarget.querySelector(".trash-icon");
              if (trashIcon) trashIcon.style.visibility = "hidden";
            }}
            onClick={() => onChatClick(chat)}
            style={{
              cursor: "pointer",
              padding: "10px",
              borderRadius: "8px",
              paddingLeft: "20px",
              backgroundColor:
                selectedChat?.chat_id === chat.chat_id
                  ? "rgb(0 21 42 / 9%)"
                  : "transparent",
              transition: "background-color 0.3s",
              position: "relative",
              textTransform: "capitalize",
              color: "rgb(23, 23, 23)",
            }}
            //
          >
            {chat.title} {chat.title.length > 25 && "..."}
            <Popconfirm
              title="Are you sure to delete this chat?"
              onConfirm={() => onDeleteChat(chat.chat_id)}
              okText="Yes"
              cancelText="No"
            >
              <DeleteOutlined
                className="trash-icon"
                style={{
                  position: "absolute",
                  right: "10px",
                  top: "50%",
                  transform: "translateY(-50%)",
                  visibility: "hidden",
                  color: "#ff4d4f",
                }}
              />
            </Popconfirm>
          </List.Item>
        )}
      />
      <Button
        type="primary"
        className="primary-btn"
        onClick={handleCreateNewChat}
        icon={<PlusOutlined />}
        style={{
          margin: "20px",
          width: "calc(100% - 40px)",
          background: "rgb(237 246 255)",
          color: "rgb(0 21 42)",
          border: "none",
          height: "48px",
          borderRadius: "8px",
          fontSize: "15px",
          display: "flex",
          alignItems: "center",
          boxShadow: "none",
          border: "1px solid rgb(0 21 42 / 36%)",
        }}
      >
        New Chat
      </Button>
      <Button
        onClick={showModal}
        style={{
          margin: "0 20px 20px",
          width: "calc(100% - 40px)",
          position: "absolute",
          bottom: "24px",
          left: 0,
        }}
        icon={<SettingOutlined />}
      >
        Advanced Settings
      </Button>
      <div
        style={{
          position: "absolute",
          bottom: "12px",
          width: "100%",
          textAlign: "center",
          color: "#666",
          fontSize: "14px",
        }}
      >
        Powered By DCC
      </div>

      {/* Advanced Settings Modal */}
      <Modal
        title="Advanced Settings"
        visible={isModalVisible}
        onCancel={handleCancel}
        footer={[
          <Button key="cancel" onClick={handleCancel}>
            Cancel
          </Button>,
          <Button key="save" type="primary" onClick={handleSaveSettings}>
            Save
          </Button>,
        ]}
      >
        <div style={{ marginBottom: "16px" }}>
          <Text strong>TOP_N</Text>
          <Tooltip title="This specifies the number of top results (or 'chunks') to return from a query">
            <InfoCircleOutlined
              style={{ marginLeft: "8px", color: "#1890ff" }}
            />
          </Tooltip>
          <Slider
            min={1}
            max={10}
            value={settings.TOP_N}
            onChange={handleSliderChange("TOP_N")}
            marks={{ 1: "1", 10: "10" }}
          />
        </div>
        <div style={{ marginBottom: "16px" }}>
          <Text strong>TEMPERATURE</Text>
          <Tooltip title="This controls the randomness of the response. A lower value makes the output more deterministic, while a higher value makes it more creative.">
            <InfoCircleOutlined
              style={{ marginLeft: "8px", color: "#1890ff" }}
            />
          </Tooltip>
          <Slider
            min={0.1}
            max={1}
            step={0.1}
            value={settings.TEMPERATURE}
            onChange={handleSliderChange("TEMPERATURE")}
            marks={{ 0.1: "0.1", 1: "1" }}
          />
        </div>
        <div style={{ marginBottom: "16px" }}>
          <Text strong>TOP_P</Text>
          <Tooltip title="This is a parameter for 'nucleus sampling,' which limits the model to choosing from the smallest set of words whose cumulative probability exceeds top_p.">
            <InfoCircleOutlined
              style={{ marginLeft: "8px", color: "#1890ff" }}
            />
          </Tooltip>
          <Slider
            min={0.1}
            max={1}
            step={0.1}
            value={settings.TOP_P}
            onChange={handleSliderChange("TOP_P")}
            marks={{ 0.1: "0.1", 1: "1" }}
          />
        </div>
        <div style={{ marginBottom: "16px" }}>
          <Text strong>TOP_K</Text>
          <Tooltip title="This limits the model to picking from the top k most likely next words at each step.">
            <InfoCircleOutlined
              style={{ marginLeft: "8px", color: "#1890ff" }}
            />
          </Tooltip>
          <Slider
            min={1}
            max={10}
            value={settings.TOP_K}
            onChange={handleSliderChange("TOP_K")}
            marks={{ 1: "1", 10: "10" }}
          />
        </div>
        <div style={{ marginBottom: "16px" }}>
          <Text strong>MAX_TOKENS</Text>
          <Tooltip title="This limits the length of the response (in tokens, which are roughly words or parts of words).">
            <InfoCircleOutlined
              style={{ marginLeft: "8px", color: "#1890ff" }}
            />
          </Tooltip>
          <InputNumber
            min={1}
            max={1000000}
            value={settings.MAX_TOKENS}
            onChange={handleNumberInputChange("MAX_TOKENS")}
            style={{ width: "100%" }}
          />
        </div>
        <div style={{ marginBottom: "16px" }}>
          <Text strong>CHUNK_SIZE</Text>
          <Tooltip title="The maximum size (usually in characters, tokens, or words) of each chunk when splitting a larger piece of text into smaller segments.">
            <InfoCircleOutlined
              style={{ marginLeft: "8px", color: "#1890ff" }}
            />
          </Tooltip>
          <InputNumber
            min={1}
            max={10000}
            value={settings.CHUNK_SIZE}
            onChange={handleNumberInputChange("CHUNK_SIZE")}
            style={{ width: "100%" }}
          />
        </div>
        <div style={{ marginBottom: "16px" }}>
          <Text strong>CHUNK_OVERLAP</Text>
          <Tooltip title="The number of characters, words, or tokens that adjacent chunks share. It’s the amount of text that 'overlaps' between consecutive chunks.">
            <InfoCircleOutlined
              style={{ marginLeft: "8px", color: "#1890ff" }}
            />
          </Tooltip>
          <InputNumber
            min={1}
            max={1000}
            value={settings.CHUNK_OVERLAP}
            onChange={handleNumberInputChange("CHUNK_OVERLAP")}
            style={{ width: "100%" }}
          />
        </div>
      </Modal>

      {/* New Chat Modal */}
      <Modal
        title="Create New Chat"
        visible={isNewChatModalVisible}
        onCancel={handleNewChatCancel}
        footer={[
          <Button key="cancel" onClick={handleNewChatCancel}>
            Cancel
          </Button>,
          <Button key="create" type="primary" onClick={handleCreateNewChat}>
            Create
          </Button>,
        ]}
      >
        <Input
          placeholder="Enter chat name"
          value={newChatName}
          onChange={(e) => setNewChatName(e.target.value)}
        />
      </Modal>
    </>
  );
};

export default ChatSidebar;
