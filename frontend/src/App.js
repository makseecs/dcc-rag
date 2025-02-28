import React, { useState } from 'react';
import { Layout, Menu } from 'antd';
import { UploadOutlined, SettingOutlined } from '@ant-design/icons';
import ChatSession from './components/ChatSession';
import DocumentUpload from './components/DocumentUpload';
import SettingsModal from './components/SettingsModal';
import ChatWindow from './components/ChatWindow';
import './styles/App.css';

const { Sider, Content } = Layout;

function App() {
    const [selectedSession, setSelectedSession] = useState(null);
    const [isSettingsVisible, setSettingsVisible] = useState(false);

    return (
        <Layout style={{ minHeight: '100vh' }}>
            <Sider width={250} className="sider">
                <div className="logo">RAG Chat</div>
                <ChatSession selectedSession={selectedSession} setSelectedSession={setSelectedSession} />
                <Menu theme="dark" mode="inline">
                    {selectedSession && (
                        // asdasdas
                        <Menu.Item key="upload" icon={<UploadOutlined />}>
                            <DocumentUpload selectedSession={selectedSession} />
                        </Menu.Item>
                    )}
                    <Menu.Item key="settings" icon={<SettingOutlined />} onClick={() => setSettingsVisible(true)}>
                        Advanced Settings
                    </Menu.Item>
                </Menu>
            </Sider>
            <Layout>
                <Content className="content">
                    {selectedSession ? (
                        <ChatWindow sessionId={selectedSession} />
                    ) : (
                        <div className="welcome">Select or create a chat session to begin.</div>
                    )}
                </Content>
            </Layout>
            <SettingsModal visible={isSettingsVisible} onClose={() => setSettingsVisible(false)} />
        </Layout>
    );
}

export default App;