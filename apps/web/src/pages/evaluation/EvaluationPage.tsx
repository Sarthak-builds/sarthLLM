import { PageHeader } from '@/components/layout/PageHeader'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { useProject } from '@/data/useProject'
import { BaseTab } from './BaseTab'
import { SamplesTab } from './SamplesTab'
import { SftTab } from './SftTab'

export default function EvaluationPage() {
  const { evaluation, samples } = useProject()
  return (
    <div>
      <PageHeader
        title="Evaluation"
        description="How the pretrained base model and the SFT editing model perform, with their limits stated plainly."
      />
      <Tabs defaultValue="base">
        <TabsList>
          <TabsTrigger value="base">Base model</TabsTrigger>
          <TabsTrigger value="sft">SFT editor</TabsTrigger>
          <TabsTrigger value="samples">Samples</TabsTrigger>
        </TabsList>
        <TabsContent value="base" className="mt-4">
          <BaseTab evaluation={evaluation} />
        </TabsContent>
        <TabsContent value="sft" className="mt-4">
          <SftTab evaluation={evaluation} />
        </TabsContent>
        <TabsContent value="samples" className="mt-4">
          <SamplesTab samples={samples} />
        </TabsContent>
      </Tabs>
    </div>
  )
}
