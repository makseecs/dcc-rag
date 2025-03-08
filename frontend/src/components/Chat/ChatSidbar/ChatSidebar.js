import React from "react";
import { List, Popconfirm, Typography, Button } from "antd";
import { DeleteOutlined } from "@ant-design/icons";

import "./ChatSidebar.css";

const { Text } = Typography;

const ChatSidebar = ({ chats, selectedChat, onChatClick, onDeleteChat }) => {
  return (
    <>
      <div
        style={{
          padding: "20px",
          fontWeight: "bold",
          borderBottom: "1px solid #ddd",
        }}
      >
        Your Chats
      </div>
      <div className="chatSidebarContainer">
        <div className="chatSidebar">
          <List
            dataSource={chats}
            renderItem={(chat) => (
              <List.Item
                onMouseEnter={(e) => {
                  const trashIcon =
                    e.currentTarget.querySelector(".trash-icon");
                  if (trashIcon) trashIcon.style.visibility = "visible";
                }}
                onMouseLeave={(e) => {
                  const trashIcon =
                    e.currentTarget.querySelector(".trash-icon");
                  if (trashIcon) trashIcon.style.visibility = "hidden";
                }}
                onClick={() => onChatClick(chat)}
                style={{
                  cursor: "pointer",
                  padding: "10px",
                  backgroundColor:
                    selectedChat?.chat_id === chat.chat_id
                      ? "#d1e7fd"
                      : "transparent",
                  transition: "background-color 0.3s",
                  position: "relative",
                }}
              >
                {chat.title}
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
          <Button type="primary" style={{ margin: "20px" }}>
            New Chat
          </Button>
        </div>
        <div className="footerNote">
          {" "}
          Chat Application ©2025 Created by DCC Technologies
        </div>
      </div>
    </>
  );
};

export default ChatSidebar;
