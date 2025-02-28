import React, { useState, useEffect } from 'react';
import { Modal, Form, InputNumber, Input, Button, message } from 'antd';
import { api } from '../services/api';

function SettingsModal({ visible, onClose }) {
    const [form] = Form.useForm();
    const [loading, setLoading] = useState(false);

    useEffect(() => {
        if (visible) {
            api.getSettings().then((response) => {
                console.log(response.data)
                form.setFieldsValue(response.data)
            }
            );
        }
    }, [visible, form]);

    const onFinish = async (values) => {
        setLoading(true);
        try {
            await api.updateSettings(values);
            message.success("Settings updated successfully!");
            onClose();
        } catch (e) {
            message.error("Failed to update settings: " + e.message);
        }
        setLoading(false);
    };

    return (
        <Modal
            title="Advanced Settings"
            visible={visible}
            onCancel={onClose}
            footer={null}
            width={600}
        >
            <Form
                form={form}
                onFinish={onFinish}
                layout="vertical"
                size="large"
            >
                <Form.Item name="CHUNK_SIZE" label="Chunk Size">
                    <InputNumber min={100} max={2000} style={{ width: '100%' }} />
                </Form.Item>
                <Form.Item name="CHUNK_OVERLAP" label="Chunk Overlap">
                    <InputNumber min={0} max={500} style={{ width: '100%' }} />
                </Form.Item>
                <Form.Item name="MODEL_NAME" label="LLM Model">
                    <Input style={{ width: '100%' }} />
                </Form.Item>
                <Form.Item name="EMBEDDING_MODEL" label="Embedding Model">
                    <Input style={{ width: '100%' }} />
                </Form.Item>
                <Form.Item name="BATCH_SIZE" label="Batch Size">
                    <InputNumber min={10} max={500} style={{ width: '100%' }} />
                </Form.Item>
                <Form.Item>
                    <Button type="primary" htmlType="submit" loading={loading} size="large" block>
                        Save Settings
                    </Button>
                </Form.Item>
            </Form>
        </Modal>
    );
}

export default SettingsModal;